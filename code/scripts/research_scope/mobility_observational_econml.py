"""Direct EconML fits on observed inpatient hospital-days in the 2024 Chronos replay."""

import argparse

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from econml.dr import DRLearner
from mobility_demand_learners import EXPOSURES, model
from mobility_demand_panel import DEST
from mobility_demand_scores import DAYS, WEIGHTS, ci, group_list, national_weights
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from threadpoolctl import threadpool_limits

from sense_energy.features.thermal import join_daily

OUT = DEST / "econml"
MODIFIERS = ["log_level", "weekend_ratio", "night_ratio", "log_area"]
SEED = 27


def design(frame, controls):
    """Fit scales and imputation on the period before the first evaluation fold."""
    pre = frame.day.lt(DAYS[0])
    ref = frame.loc[pre].drop_duplicates("site")[MODIFIERS]
    x = ((frame[MODIFIERS] - ref.mean()) / ref.std()).to_numpy()
    controls = [c for c in controls if c not in MODIFIERS and c != "area"]
    raw = frame[controls].astype(float)
    filled = raw.fillna(raw.loc[pre].median()).fillna(0)
    site = pd.get_dummies(frame.site, dtype=float)
    w = pd.concat([filled, raw.isna().astype(float), site], axis=1).to_numpy()
    assert np.isfinite(x).all() and np.isfinite(w).all()
    folds = []
    for start in pd.date_range(DAYS[0], DAYS[-1], freq="MS"):
        train = np.flatnonzero(frame.day <= start - pd.Timedelta(days=2))
        test = np.flatnonzero(frame.day.between(start, start + pd.offsets.MonthEnd()))
        assert len(test) and frame.day.iloc[train].max() < frame.day.iloc[
            test
        ].min() - pd.Timedelta(days=1)
        folds.append((train, test))
    held = np.concatenate([test for _, test in folds])
    np.testing.assert_array_equal(held, np.flatnonzero(~pre))
    return x, w, folds, held


def collect(meta, sites, pct, counts, method, term, outcome, rows):
    """Aggregate percentage contrasts across supported hospitals, preserving bootstrap draws."""
    sites = pd.Index(sites)
    if not len(sites):
        return
    assert pct.shape[1] == len(sites)
    nweight, share = national_weights(meta.loc[sites])
    groups = [
        (level, name, members)
        for level, name, members in group_list(meta)
        if name != "All metered sites"
    ]
    groups += [("site", s, [s]) for s in sites]
    groups += [("case_mix", "England type-weighted hospital", nweight[nweight > 0].index)]
    for level, name, members in groups:
        subset = sites.intersection(members)
        if not len(subset):
            continue
        wt = nweight.loc[subset] if level == "case_mix" else np.ones(len(subset))
        avg = np.average(pct[:, sites.get_indexer(subset)], axis=1, weights=wt)
        lo, hi = ci(avg) if len(avg) > 1 else (np.nan, np.nan)
        rows.append(
            dict(
                outcome=outcome,
                treatment=term,
                estimator=method,
                level=level,
                group=name,
                sites=len(subset),
                trusts=meta.loc[subset, "trust_id"].nunique(),
                site_days=int(counts.loc[subset].sum()),
                change_pct=avg[0],
                lo=lo,
                hi=hi,
                england_type_coverage=share if level == "case_mix" else np.nan,
            )
        )


def linear_draws(days, x, t_res, y_res, date_effects=False):
    # Refit the linear final stage with synchronous circular 14-day blocks.
    # Frequencies are applied to sufficient statistics so all sites move together.
    features = np.column_stack([np.ones(len(x)), x])
    t_res = t_res.reshape(len(x), -1)
    z = (t_res[:, :, None] * features[:, None, :]).reshape(len(x), -1)
    gr = np.zeros((len(DAYS), z.shape[1], z.shape[1]))
    rhs = np.zeros((len(DAYS), z.shape[1]))
    for date, idx in days.groupby(days).indices.items():
        k = DAYS.get_loc(date)
        cov, response = z[idx], y_res[idx]
        if date_effects:
            # Absorb a common intercept on each calendar date, including in the
            # treatment-by-modifier interactions used for heterogeneous slopes.
            cov = cov - cov.mean(axis=0)
            response = response - response.mean()
        gr[k] = cov.T @ cov
        rhs[k] = cov.T @ response
    matrices = (WEIGHTS @ gr.reshape(len(DAYS), -1)).reshape(-1, z.shape[1], z.shape[1])
    coef = np.linalg.pinv(matrices, hermitian=True) @ (WEIGHTS @ rhs)[:, :, None]
    coef[np.linalg.matrix_rank(matrices) != z.shape[1]] = np.nan
    return coef.reshape(len(WEIGHTS), t_res.shape[1], features.shape[1])


def continuous(
    panel,
    meta,
    exposure,
    rows,
    diagnostics,
    specs,
    outcome_col="forecast_residual",
    outcome_label="same_day",
):
    terms, controls = specs[exposure]
    f = panel.dropna(subset=terms + [outcome_col]).reset_index(drop=True)
    x, w, folds, held = design(f, controls)
    t = f[terms].to_numpy() if len(terms) > 1 else f[terms[0]].to_numpy()
    y_vec = f[outcome_col].to_numpy()
    kwargs = dict(
        model_y=model(),
        model_t=MultiOutputRegressor(model()) if len(terms) > 1 else model(),
        cv=folds,
        random_state=SEED,
    )
    lin = LinearDML(**kwargs).fit(y_vec, t, X=x, W=w, cache_values=True, inference=None)
    forest = CausalForestDML(
        **kwargs,
        n_estimators=160,
        max_depth=5,
        min_samples_leaf=50,
        honest=True,
        n_jobs=4,
        inference=False,
    )
    forest.fit(y_vec, t, X=x, W=w, inference=None)
    g = f.iloc[held].reset_index(drop=True)
    yr, tr, cached_x, cached_w = lin.residuals_
    np.testing.assert_array_equal(cached_x, x[held])
    np.testing.assert_array_equal(cached_w, w[held])
    tr = tr.reshape(len(g), -1)
    coef = linear_draws(g.day, x[held], tr, yr)
    lookup = pd.DataFrame(x[held], index=g.site).groupby(level=0).first()
    lin_direct = lin.const_marginal_effect(lookup.to_numpy()).reshape(len(lookup), -1)
    cf = forest.const_marginal_effect(lookup.to_numpy()).reshape(len(lookup), -1)
    profiles = np.column_stack([np.ones(len(lookup)), lookup])
    slopes = coef @ profiles.T
    date_slopes = linear_draws(g.day, x[held], tr, yr, date_effects=True) @ profiles.T
    np.testing.assert_allclose(slopes[0].T, lin_direct, atol=1e-7)
    counts = g.groupby("site").size()
    for j, term in enumerate(terms):
        sd = pd.Series(tr[:, j], index=g.site).groupby(level=0).std()
        positive = g[term].gt(0).groupby(g.site).sum()
        eligible = (counts >= 35) & (sd > 0.03)
        if exposure == "temperature":
            eligible &= positive >= 12
        sites = eligible[eligible].index
        idx = lookup.index.get_indexer(sites)
        mult = 1 if exposure == "temperature" else np.log(1.1)
        for name, estimates in [
            ("LinearDML", slopes[:, j, idx]),
            ("CausalForestDML", cf[idx, j][None, :]),
            ("DML_date_FE", date_slopes[:, j, idx]),
        ]:
            collect(
                meta,
                sites,
                100 * np.expm1(mult * estimates),
                counts,
                name,
                term,
                outcome_label,
                rows,
            )
        diagnostics.append(
            dict(
                treatment=term,
                outcome=outcome_label,
                observed_days=len(g),
                supported_days=counts.loc[sites].sum(),
                supported_sites=len(sites),
                median_site_residual_sd=sd.loc[sites].median(),
                within_date_variance_share=(
                    (
                        pd.Series(tr[:, j]) - pd.Series(tr[:, j]).groupby(g.day).transform("mean")
                    ).var()
                    / tr[:, j].var(ddof=1)
                ),
            )
        )
    print(exposure, outcome_label, "completed", flush=True)


def busy_days(panel, meta, outcome, rows, diagnostics, specs):
    label = "forecast_residual" if outcome == "same_day" else "previous_residual"
    f = panel.dropna(subset=["log_visits", "visit_week", label]).reset_index(drop=True)
    x, w, folds, held = design(f, specs["visitation"][1])
    t = (f.log_visits - f.visit_week >= np.log(1.2)).astype(int).to_numpy()
    y = f[label].to_numpy()
    est = DRLearner(
        model_regression=model(),
        model_propensity=HistGradientBoostingClassifier(
            max_iter=80,
            min_samples_leaf=40,
            max_leaf_nodes=12,
            l2_regularization=8,
            learning_rate=0.065,
            early_stopping=False,
            random_state=SEED,
        ),
        model_final=Ridge(alpha=2),
        cv=folds,
        min_propensity=0.05,
        random_state=SEED,
    )
    est.fit(y, t, X=x, W=w, inference=None)
    prob = np.full(len(f), np.nan)
    score = np.full(len(f), np.nan)
    for (_, ix), prop, reg in zip(
        folds, est.models_propensity[0], est.models_regression[0], strict=True
    ):
        xx = np.column_stack([x[ix], w[ix]])
        prob[ix] = prop.predict_proba(xx)[:, 1]
        p = np.clip(prob[ix], 0.05, 0.95)
        m0 = reg.predict(np.column_stack([xx, np.zeros(len(ix))]))
        m1 = reg.predict(np.column_stack([xx, np.ones(len(ix))]))
        score[ix] = m1 - m0 + t[ix] * (y[ix] - m1) / p - (1 - t[ix]) * (y[ix] - m0) / (1 - p)
    assert np.isfinite(score[held]).all()
    np.testing.assert_allclose(
        Ridge(alpha=2).fit(x[held], score[held]).predict(x[held]), est.effect(x[held]), atol=1e-8
    )
    g = f.iloc[held][["site", "day"]].assign(
        t=t[held], p=prob[held], score=score[held], fitted=est.effect(x[held])
    )
    overlap = g.p.between(0.05, 0.95)
    for method, data in [("DRLearner", g), ("AIPW", g), ("AIPW_overlap", g[overlap])]:
        counts = data.groupby("site").size()
        treated = data.groupby("site").t.sum()
        sites = counts[(counts >= 35) & (treated >= 10) & (counts - treated >= 10)].index
        if method == "DRLearner":
            vals = data.groupby("site").fitted.mean().loc[sites].to_numpy()[None, :]
        else:
            wide = data.pivot(index="day", columns="site", values="score").reindex(
                index=DAYS, columns=sites
            )
            den = WEIGHTS @ wide.notna().to_numpy(dtype=float)
            vals = (WEIGHTS @ wide.fillna(0).to_numpy()) / np.where(den > 0, den, np.nan)
        collect(meta, sites, 100 * np.expm1(vals), counts, method, "busy_visits", outcome, rows)
    diagnostics.append(
        dict(
            treatment="busy_visits",
            outcome=outcome,
            observed_days=len(g),
            busy_days=int(g.t.sum()),
            in_overlap=int(overlap.sum()),
            p01=g.p.quantile(0.01),
            p99=g.p.quantile(0.99),
            supported_sites=len(sites),
            supported_days=counts.loc[sites].sum(),
        )
    )
    print("busy visits", outcome, "completed", flush=True)


def run(thermal=False):
    panel = pd.read_parquet(DEST / "panel.parquet").dropna(
        subset=["hospital_type", "actual", "chronos"]
    )
    panel = panel.sort_values(["day", "site"]).reset_index(drop=True)
    assert (
        not panel.duplicated(["site", "day"]).any()
        and (panel[["actual", "chronos", "area"]] > 0).all().all()
    )
    panel["forecast_residual"] = np.log(panel.actual / panel.chronos)
    panel["log_actual"] = np.log(panel.actual)
    specs = EXPOSURES.copy()
    dest = OUT
    if thermal:
        panel = join_daily(panel, "observed")
        specs["temperature"] = (["obs_hdd15_5", "obs_cdd18"], EXPOSURES["temperature"][1])
        for key in ("visitation", "traffic"):
            terms, controls = specs[key]
            specs[key] = (terms, controls + ["obs_hdd15_5", "obs_cdd18", "obs_free_running_c"])
        dest = OUT / "station_thermal"
    panel["log_area"] = np.log(panel.area)
    prev = panel[["site", "day", "forecast_residual"]].rename(
        columns={"forecast_residual": "previous_residual"}
    )
    prev.day += pd.Timedelta(days=1)
    panel = panel.merge(prev, how="left", on=["site", "day"], validate="one_to_one")
    meta = pd.read_csv(DEST / "roster.csv").dropna(subset="hospital_type").set_index("site")
    rows, diagnostics = [], []
    with threadpool_limits(limits=2):
        for exposure in specs:
            continuous(
                panel, meta, exposure, rows, diagnostics, specs, "forecast_residual", "same_day"
            )
            # Structural demand outcome avoids conditioning/differencing on Chronos lag predictions
            continuous(
                panel,
                meta,
                exposure,
                rows,
                diagnostics,
                specs,
                "log_actual",
                "structural_log_demand",
            )
        for outcome in ["same_day", "previous_day_placebo"]:
            busy_days(panel, meta, outcome, rows, diagnostics, specs)
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "estimates.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(dest / "support.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--thermal",
        action="store_true",
        help="Use multi-station degree-day exposures and activity controls",
    )
    run(parser.parse_args().thermal)
