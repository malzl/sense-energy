"""Cross-check size and CHP contrasts and transport of historical error rankings."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from site_analysis import DEST, NATIVE, attach_groups, average, per_case, strata
from site_clusters import axes, reference
from site_difficulty import load_difficulty
from threadpoolctl import threadpool_limits

LABEL = "large_c32768_flag"


def profile_training(v, earlier, final):
    # No later outcomes enter fitting, scaling or ranking the predictors.
    basic = reference()[0]
    types = pd.get_dummies(v.service, dtype=float).to_numpy()
    unit = pd.get_dummies(v.chp, dtype=float).to_numpy()
    climate = v[
        ["rain_mm_y", "humidity_pct", "wind_ms", "temperature_c", "solar_kwh_m2"]
    ].to_numpy()
    y = np.log(earlier)
    results = []
    for group, include in [
        ("all", np.ones(len(v), bool)),
        ("known area and CHP", v.floor_m2.notna().to_numpy() & v.chp.ne("Unknown").to_numpy()),
    ]:
        area = np.log2(v.floor_m2.to_numpy())
        estate = np.column_stack([area, unit])
        pred = {}
        for trust in v.trust[include].unique():
            train = include & v.trust.ne(trust).to_numpy()
            test = include & ~train
            assert not set(v.trust[test]) & set(v.trust[train])
            rank = axes(basic, train)[0]
            options = {
                "Historical mean": np.ones((len(v), 1)),
                "Service": types,
                "Weather": climate,
                "Log import": np.log(v.import_kw.to_numpy()[:, None]),
                "Weekly cycle": rank[:, [0]],
                "Weekly variation": rank[:, [1]],
                "Both profile axes": rank,
                "Profile and service": np.column_stack([rank, types]),
                "Earlier interval width": np.log(v.earlier_width.to_numpy()[:, None]),
            }
            if group != "all":
                options.update(
                    {
                        "Area": area[:, None],
                        "Area and CHP": estate,
                        "Estate and service": np.column_stack([estate, types]),
                        "Estate, service, weather": np.column_stack([estate, types, climate]),
                        "Estate, service, profiles": np.column_stack([estate, types, rank]),
                    }
                )
            for name, x in options.items():
                sd = x[train].std(0)
                a = (x - x[train].mean(0)) / np.where(sd > 1e-8, sd, 1)
                penalty = np.eye(a.shape[1]) * train.sum() * 0.1
                beta = np.linalg.solve(
                    a[train].T @ a[train] + penalty, a[train].T @ (y[train] - y[train].mean())
                )
                pred.setdefault(name, np.full(len(v), np.nan))[test] = np.exp(
                    y[train].mean() + a[test] @ beta
                )
        pred["Own earlier CRPS"] = earlier
        target = final[include]
        provider = v.trust[include].to_numpy()
        for name, value in pred.items():
            est = value[include]
            assert np.isfinite(est).all()
            delta = abs(est - target)
            loo = [delta[provider != t].mean() for t in np.unique(provider)]
            results.append(
                dict(
                    sample=group,
                    predictor=name,
                    sites=len(target),
                    trusts=len(np.unique(provider)),
                    mae=delta.mean(),
                    median_ae=np.median(delta),
                    spearman=spearmanr(est, target).statistic
                    if name != "Historical mean"
                    else np.nan,
                    omit_scored_trust_min=min(loo),
                    omit_scored_trust_max=max(loo),
                )
            )
    z = pd.DataFrame(results)
    z.to_csv(DEST / "predict_difficulty.csv", index=False, float_format="%.8g")
    print(z[["sample", "predictor", "mae", "spearman"]].round(3).to_string(index=False))


def validate(v, scores):
    rows = []
    for model, z in scores.items():
        a = v.join(z)
        a["crps_rebased"] = 200 * a.crps_kwh / a.actual_kw
        for label, mask in [
            ("largest area third", a.area == "Upper"),
            ("all known", a.chp != "Unknown"),
        ]:
            x = a.loc[mask & (a.chp != "Unknown")]
            positive = x.chp.eq("Reported units")
            for key in [
                "crps",
                "crps_rebased",
                "mae",
                "crps_kwh",
                "mae_kw",
                "coverage",
                "width",
                "bias",
                "floor_m2",
                "import_kw",
                "weekday_cv",
                "coverage_pct",
            ]:
                p = x.loc[positive, key]
                q = x.loc[~positive, key]
                diff = p.mean() - q.mean()
                trust = x.trust
                loo = [
                    p[trust.loc[p.index] != t].mean() - q[trust.loc[q.index] != t].mean()
                    for t in trust.unique()
                ]
                rows.append(
                    dict(
                        group=label,
                        model=model,
                        measure=key,
                        units_sites=len(p),
                        zero_sites=len(q),
                        units_trusts=trust[positive].nunique(),
                        zero_trusts=trust[~positive].nunique(),
                        common_trusts=len(set(trust[positive]) & set(trust[~positive])),
                        units_mean=p.mean(),
                        zero_mean=q.mean(),
                        units_median=p.median(),
                        zero_median=q.median(),
                        difference=diff,
                        units_without_largest_value=p.drop(p.idxmax()).mean(),
                        omit_trust_min=min(loo),
                        omit_trust_max=max(loo),
                    )
                )
    pd.DataFrame(rows).to_csv(DEST / "chp_contrasts.csv", index=False, float_format="%.8g")


def main():
    d, r, y, h, cc, v, w = strata()
    v = attach_groups(v)
    earlier = load_difficulty()
    results = per_case(1, d, r, y, w)
    scores = {name: average(z) for name, z in results.items()}
    profile_training(v, earlier.pre_crps_pct.to_numpy(), scores[LABEL].crps.to_numpy())
    validate(v, scores)
    rows = []
    for model, x in scores.items():
        # Compare the same forecasts with and without a shared denominator.
        for key, width, target in [
            ("fixed", v.earlier_width, x.crps),
            ("different periods", v.earlier_width, 200 * x.crps_kwh / x.actual_kw),
            ("physical units", v.earlier_width * v.scale_kwh / 100, x.crps_kwh),
        ]:
            omit = [
                width[v.trust != t].corr(target[v.trust != t], method="spearman")
                for t in v.trust.unique()
            ]
            rows.append(
                dict(
                    model=model,
                    scaling=key,
                    sites=len(v),
                    rho=width.corr(target, method="spearman"),
                    omit_low=min(omit),
                    omit_high=max(omit),
                )
            )
    pd.DataFrame(rows).to_csv(DEST / "width_check.csv", index=False, float_format="%.8g")
    # Error levels and concentration of high/low forecasts by observed weather and group.
    f = results[NATIVE]
    for name in ("crps", "mae", "actual_kw", "predicted_kw"):
        assert f[name].notna().all()
    # Check for outsized influence of the fixed pre-test scale in wet-day contrasts.
    compare = []
    for model in [NATIVE, LABEL, "lgb_long_temp"]:
        z = results[model].copy()
        idx = z.j.to_numpy()
        z["rebased"] = 200 * z.crps_kwh / scores[model].actual_kw.to_numpy()[idx]
        z["typical"] = 100 * z.crps_kwh / np.maximum(v.scale_kwh.to_numpy()[idx], 0.01)
        np.testing.assert_allclose(z.typical, z.crps)
        z = z.loc[(z.n == 48) & ~z.holiday]
        for tag, flag in [("same day", z.rain >= 10), ("next day", z.yesterday >= 10)]:
            indices = [z.j, z.day.dt.to_period("M"), z.weekday, flag]
            g = z.groupby(indices)
            count = g.size().unstack().dropna()
            for measure in ["crps", "rebased", "mae", "bias", "crps_kwh"]:
                t = g[measure].mean().unstack().dropna()
                delta = t[True] - t[False]
                per = (delta * count[True]).groupby(level=0).sum() / count[True].groupby(
                    level=0
                ).sum()
                for key, sub in [
                    ("all", per),
                    ("acute", per[r.acute.to_numpy()[per.index]]),
                    ("known zero CHP", per[v.chp.eq("Reported zero").to_numpy()[per.index]]),
                ]:
                    compare.append(
                        dict(
                            model=model,
                            event=tag,
                            metric=measure,
                            group=key,
                            n=len(sub),
                            mean=sub.mean(),
                            median=sub.median(),
                            q25=sub.quantile(0.25),
                            q75=sub.quantile(0.75),
                            positive_change=(sub > 0).sum(),
                            min_deleted=(sub.sum() - sub.max()) / (len(sub) - 1),
                            max_deleted=(sub.sum() - sub.min()) / (len(sub) - 1),
                        )
                    )
    pd.DataFrame(compare).to_csv(DEST / "wet_robustness.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
