"""Verify the frozen day-ahead class-indicator ablation on matching half-hours."""

import json

from type_lgb import BASE, DEST, EXTRA, FEATURES, LOG, OUT, PARAMS, classes, trees  # isort: skip

import lightgbm as lgb
import numpy as np
import pandas as pd
from common import LEVELS, WIS_INDEX, load_panel
from score import DRAWS, Panel, crps13, test_cases

AUGMENTED = BASE + "_class"
GROUPS = ("all", "acute", "other_inpatient", "other_clinical")
SEED = 413
PAIRED = ("mae", "crps", "crps7", "wis", "coverage80", "width80")


def load_predictions(work):
    a, roster = load_panel()
    c = test_cases(1)
    np.testing.assert_array_equal(np.load(work / "keys.npy"), c[["first", "last", "j"]].to_numpy())
    assert (c["first"] - c["last"] == 16).all()
    assert c.issue.eq(c.day - pd.Timedelta(hours=7, minutes=30)).all()
    panel = Panel(c, a, roster, block_days=14)
    assert (len(panel.y), len(np.unique(panel.case)), len(panel.sites)) == (1199016, 25206, 77)
    q0 = np.load(OUT / "forecasts/d01" / f"{BASE}.npy")
    pred = np.column_stack([np.load(work / f"pred_{k}.npy") for k in range(len(trees.QUANTILES))])
    q1 = trees.finish(pred, np.load(work / "level.npy")).astype("float32")
    assert q0.shape == q1.shape == (len(c), 48, len(LEVELS))
    for q in (q0, q1):
        assert np.isfinite(q).all() and (q >= 0).all() and (np.diff(q, axis=-1) >= 0).all()
    ordering = dict(
        augmented_uncorrected_crossed_slots=int((np.diff(pred, axis=1) < 0).any(1).sum()),
        augmented_raw_upper_below_max_slots=int((pred[:, -1] < pred.max(1)).sum()),
        all_predicted_slots=len(pred),
    )
    return panel, roster, q0, q1, ordering


def losses(panel, q):
    """Archive scoring, plus central 50/80/90% interval coverage and width."""
    data = panel.losses(q)
    data["mae"] = data.pop("ae")
    data.pop("cover80")
    dist = q[panel.mask].astype("float64")
    # Interpolation precedes the v2 zero floor. Where the floor binds, a
    # supplementary level may carry information about the uncensored slope.
    # Away from zero the 7- and 13-level CRPS must agree within float32 precision.
    data["crps7"] = crps13(panel.y, dist[:, WIS_INDEX], trees.QUANTILES)
    check = dist[:, 0] > 0
    np.testing.assert_allclose(
        data["crps7"][check],
        data["crps"][check],
        atol=2e-7 * np.max(dist),
    )
    for level in (50, 80, 90):
        ends = np.array([100 - level, 100 + level]) / 200
        indices = np.searchsorted(LEVELS, ends)
        np.testing.assert_array_equal(LEVELS[indices], ends)
        lo, hi = dist[:, indices].T
        data[f"coverage{level}"] = 100.0 * ((panel.y >= lo) & (panel.y <= hi))
        data[f"width{level}"] = hi - lo
    return data


def group_scores(panel, roster, methods):
    kind = classes(roster)
    trust = roster.trust.str.strip().to_numpy()
    scale = roster.scale_kwh.to_numpy()
    np.testing.assert_array_equal(scale[panel.site], panel.scale)
    summary, paired = [], []
    for idx, label in enumerate(GROUPS):
        sites = np.arange(len(roster)) if idx == 0 else np.flatnonzero(kind == idx - 1)
        keep = np.isin(panel.site, sites)
        trusts, group = np.unique(trust[sites], return_inverse=True)
        common = dict(
            group=label,
            sites=len(sites),
            trusts=len(trusts),
            dates=len(np.unique(panel.day[keep])),
            site_days=len(np.unique(panel.case[keep])),
            scored_slots=keep.sum(),
        )
        for model, values in methods.items():
            row = dict(**common, model=model)
            for name, loss in values.items():
                means = panel.site_means(loss)[sites]
                if name.startswith("coverage"):
                    row[name + "_pct"] = means.mean()
                else:
                    row[name + "_kwh"] = means.mean()
                    row[name + "_scaled_pct"] = 100 * (means / scale[sites]).mean()
            summary.append(row)
        for block_days in (14, 28):
            estimate = bootstrap(panel, sites, group, block_days)
            for name in PAIRED:
                delta = methods[AUGMENTED][name] - methods[BASE][name]
                diff = delta if name.startswith("coverage") else 100 * delta / panel.scale
                result = estimate(diff)
                key = name + ("_pct" if name.startswith("coverage") else "_scaled_pct")
                np.testing.assert_allclose(
                    result["delta_pp"], summary[-1][key] - summary[-2][key], atol=1e-10
                )
                if name in ("mae", "crps", "crps7", "wis"):
                    result["relative_scaled_gain_pct"] = (
                        -100 * result["delta_pp"] / summary[-2][key]
                    )
                    result["delta_kwh"] = summary[-1][name + "_kwh"] - summary[-2][name + "_kwh"]
                paired.append(dict(**common, metric=name, block_days=block_days, **result))
    return pd.DataFrame(summary), pd.DataFrame(paired)


def bootstrap(panel, sites, group, block_days):
    """Shared calendar draws and trust draws, preserving site-weighted estimands."""
    b = panel.block // (block_days // 14)
    nb = int(b.max()) + 1
    ntrust = int(group.max()) + 1
    cell = b * len(panel.sites) + panel.site

    def cells(weights=None):
        return np.bincount(cell, weights=weights, minlength=nb * len(panel.sites)).reshape(nb, -1)[
            :, sites
        ]

    n = cells()
    w = np.random.default_rng(SEED).multinomial(nb, np.full(nb, 1 / nb), size=DRAWS)
    wt = np.random.default_rng(SEED + 1).multinomial(
        ntrust, np.full(ntrust, 1 / ntrust), size=DRAWS
    )[:, group]
    denom = w @ n
    active = (denom > 0).all(1)
    wt = wt / wt.sum(1, keepdims=True)
    group_size = np.bincount(group)
    assert (n.sum(0)[None, :] - n > 0).all()

    def estimate(delta):
        sums = cells(delta)
        by_site = sums.sum(0) / n.sum(0)
        by_trust = np.bincount(group, weights=by_site) / group_size
        leave_trust = (by_site.sum() - by_trust * group_size) / (len(sites) - group_size)
        leave_block = ((sums.sum(0) - sums) / (n.sum(0) - n)).mean(1)
        replicates = (w[active] @ sums) / denom[active]
        lower_time, upper_time = np.quantile(replicates.mean(1), [0.025, 0.975])
        lower_trust, upper_trust = np.quantile(wt @ by_site, [0.025, 0.975])
        lower_joint, upper_joint = np.quantile((replicates * wt[active]).sum(1), [0.025, 0.975])
        return dict(
            delta_pp=by_site.mean(),
            sites_lower=(by_site < 0).sum(),
            trusts_lower=(by_trust < 0).sum(),
            equal_trust_delta_pp=by_trust.mean(),
            trust_omission_min_pp=leave_trust.min(),
            trust_omission_max_pp=leave_trust.max(),
            time_omission_min_pp=leave_block.min(),
            time_omission_max_pp=leave_block.max(),
            time_95_lo_pp=lower_time,
            time_95_hi_pp=upper_time,
            trust_95_lo_pp=lower_trust,
            trust_95_hi_pp=upper_trust,
            joint_95_lo_pp=lower_joint,
            joint_95_hi_pp=upper_joint,
            draws=active.sum(),
            blocks=nb,
        )

    return estimate


def quantiles(panel, roster, forecasts):
    kind = classes(roster)
    scale = roster.scale_kwh.to_numpy()
    rows = []
    for model, q in forecasts.items():
        dist = q[panel.mask].astype("float64")
        for k, alpha in enumerate(LEVELS):
            residual = panel.y - dist[:, k]
            qloss = panel.site_means(np.maximum(alpha * residual, (alpha - 1) * residual))
            lower = panel.site_means(residual < 0)
            upper = panel.site_means(residual <= 0)
            for idx, label in enumerate(GROUPS):
                group = np.ones(len(roster), bool) if idx == 0 else kind == idx - 1
                rows.append(
                    dict(
                        model=model,
                        group=label,
                        quantile=alpha,
                        fitted=k in WIS_INDEX,
                        observed_lt=lower[group].mean(),
                        observed_le=upper[group].mean(),
                        pinball_kwh=qloss[group].mean(),
                        pinball_scaled_pct=100 * (qloss[group] / scale[group]).mean(),
                    )
                )
    return pd.DataFrame(rows)


def training_log(work):
    rows = []
    for k, alpha in enumerate(trees.QUANTILES):
        extra = json.loads((work / f"fit_{k}.json").read_text())
        archive = LOG[BASE]["quantiles"][f"{alpha:g}"]
        assert extra["alpha"] == alpha and extra["rounds"] == archive["best_iteration"]
        assert list(extra["gain"]) == FEATURES
        gain = extra["gain"]
        total = sum(gain.values())
        rows.append(
            dict(
                quantile=alpha,
                rounds=extra["rounds"],
                threads=extra["threads"],
                baseline_validation_pinball=archive["validation_pinball_level_units"],
                class_validation_pinball=extra["validation_pinball"],
                total_class_gain_pct=100 * sum(gain[key] for key in EXTRA) / total,
                **{name + "_gain_pct": 100 * gain[name] / total for name in EXTRA},
                fit_seconds=extra["fit_seconds"],
                fit_and_predict_seconds=extra["total_seconds"],
            )
        )
    return pd.DataFrame(rows)


def check_baseline(panel, baseline):
    source = pd.read_csv(OUT / "scores/trees_temperature_pairs_d01.csv")
    wis = panel.scaled(baseline["wis"])
    archived = source.loc[source.a.eq(BASE), "wis_a"].to_numpy()
    assert len(archived)
    np.testing.assert_allclose(archived, wis, rtol=1e-12)
    return wis


def score(work):
    fits = training_log(work)
    panel, roster, q0, q1, ordering = load_predictions(work)
    methods = {BASE: losses(panel, q0), AUGMENTED: losses(panel, q1)}
    original = check_baseline(panel, methods[BASE])
    summary, paired = group_scores(panel, roster, methods)
    calibration = quantiles(panel, roster, {BASE: q0, AUGMENTED: q1})
    for row in summary.itertuples():
        fitted = calibration[
            (calibration.model == row.model) & (calibration.group == row.group) & calibration.fitted
        ]
        np.testing.assert_allclose(row.wis_scaled_pct, 2 * fitted.pinball_scaled_pct.mean())
    # Independent agreement with v2's own calendar-block score.
    for key in ("mae", "crps", "wis"):
        ref = panel.paired(methods[AUGMENTED][key], methods[BASE][key])
        r = paired[
            (paired.group == "all") & (paired.metric == key) & (paired.block_days == 14)
        ].iloc[0]
        np.testing.assert_allclose(
            [ref["change"], ref["lo"], ref["hi"], ref["sites_better"]],
            [r.delta_pp, r.time_95_lo_pp, r.time_95_hi_pp, r.sites_lower],
            atol=1e-10,
        )
    meta = dict(
        lightgbm=lgb.__version__,
        baseline_archive="results/experiments/hospital_forecast_v2/forecasts/d01/lgb_long_temp.npy",
        archived_scaled_wis=original,
        paired_mask="v2 own-origin day-one test, eligible original non-clock-change slots",
        baseline_features=trees.WITH_TEMP,
        class_features=EXTRA,
        archived_params=PARAMS,
        boosting_rounds=int(fits.rounds.sum()),
        round_source="Baseline validation optimum at each quantile, fixed for both arms",
        static=True,
        rows={k: LOG[BASE][k + "_rows"] for k in ("train", "validation", "test")},
        scored_slots=len(panel.y),
        fitted_levels=trees.QUANTILES.tolist(),
        reported_levels=LEVELS.tolist(),
        bootstrap_draws=DRAWS,
        bootstrap_seed=SEED,
        trust_seed=SEED + 1,
        ordering=ordering,
    )
    DEST.mkdir(parents=True, exist_ok=True)
    for name, result in (
        ("scores", summary),
        ("paired", paired),
        ("fits", fits),
        ("quantiles", calibration),
    ):
        result.to_csv(DEST / f"{name}.csv", index=False, float_format="%.10g")
    (DEST / "checks.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        summary[
            ["group", "model", "mae_scaled_pct", "crps_scaled_pct", "coverage80_pct", "width80_kwh"]
        ].to_string(index=False)
    )
