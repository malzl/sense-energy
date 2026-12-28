"""Group sites by archived pre-test day-ahead CRPS and measure later rank stability.

load_difficulty() only uses the pre-test archive. The script exports aggregate
summaries. The row-level grouping is available in memory for other local analyses.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
DEST = ROOT / "results/experiments/clinical_review/profiles/sites/difficulty"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from score import crps13  # noqa: E402

ARM = "large_c32768_flag"
LABELS = ["Lower error", "Middle error", "Higher error"]
PRE = ("2024-06-01", "2025-05-30")
TEST = ("2025-06-01", "2026-05-08")


def _slots(pre, details=False):
    """Retrieve ordered forecast cases before any mask, preserving archive alignment."""
    if pre:
        cases = pd.read_parquet(PANEL / "inputs/confirm.parquet")
        assert cases.eligible.all() and cases.lead.eq(1).all()
        folder, period = "confirm_d01", PRE
    else:
        cases = pd.read_parquet(PANEL / "cases/d01.parquet")
        cases = cases[cases.eligible & cases.split.eq("test")].reset_index(drop=True)
        folder, period = "d01", TEST
    pred = np.load(PANEL / "forecasts" / folder / f"{ARM}.npy", mmap_mode="r")
    assert pred.shape == (len(cases), 48, 13)
    r = pd.read_csv(PANEL / "roster.csv", usecols=["j", "scale_kwh"]).sort_values("j")
    np.testing.assert_array_equal(r.j, np.arange(77))
    use = cases.day.between(*period) & ~cases.clock_change & cases.observed.gt(0)
    c = cases[use]
    assert (str(c.day.min().date()), str(c.day.max().date())) == period
    assert (c.issue == c.day - np.timedelta64(450, "m")).all()
    assert not c.duplicated(["j", "day"]).any()
    t = c["first"].to_numpy()[:, None] + np.arange(48)
    j = c.j.to_numpy()
    with np.load(PANEL / "panel.npz") as a:
        np.testing.assert_array_equal(a["day"][t[:, 0]].astype("datetime64[ns]"), c.day)
        y = a["y"][t, j[:, None]].astype(float)
        if details:
            assert (t[:, -1] - 336 <= c["last"].to_numpy()).all()
            weekly = a["hist"][t - 336, j[:, None]].astype(float)
    obs = np.isfinite(y)
    np.testing.assert_array_equal(obs.sum(1), c.observed)
    i, h = np.nonzero(obs)
    assert len(i) == (1301154 if pre else 1199016)
    q = pred[np.flatnonzero(use)[i], h].astype(float)
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    y = y[obs]
    j = j[i]
    scale = 100 / r.scale_kwh.to_numpy()[j]
    out = dict(j=j, crps_pct=crps13(y, q) * scale)
    if details:
        err = (q[:, 6] - y) * scale
        lo, hi = q[:, 1], q[:, -2]
        out.update(
            day=c.day.to_numpy()[i],
            weekend=c.weekday.to_numpy()[i] >= 5,
            mean_pct=y * scale,
            mae_pct=np.abs(err),
            bias_pct=err,
            weekly_mae_pct=np.abs(weekly[obs] - y) * scale,
            coverage80_pct=100 * ((y >= lo) & (y <= hi)),
            width80_pct=(hi - lo) * scale,
            below10_pct=100 * (y < lo),
            above90_pct=100 * (y > hi),
        )
    return pd.DataFrame(out)


def _classify(pre):
    values = pre.groupby("j").crps_pct.mean().rename("pre_crps_pct")
    np.testing.assert_array_equal(values.index, np.arange(77))
    out = values.reset_index()
    out["difficulty"] = pd.qcut(values, 3, labels=LABELS).to_numpy()
    out["difficulty"] = pd.Categorical(out.difficulty, categories=LABELS, ordered=True)
    assert out.difficulty.value_counts(sort=False).tolist() == [26, 25, 26]
    return out[["j", "difficulty", "pre_crps_pct"]]


def load_difficulty():
    """One row per site in panel order. No later scores enter these labels."""
    return _classify(_slots(pre=True))


def _sites(slots):
    """Retain the per-site mean before averaging across the group."""
    subset = slots.groupby("j", sort=True)
    stats = subset.mean(numeric_only=True).drop(columns="weekend")
    stats["p95_abs_error_pct"] = subset.mae_pct.quantile(0.95)
    stats["slots"] = subset.size()
    stats["crps_local_pct"] = 100 * stats.crps_pct / stats.mean_pct
    assert np.isfinite(stats.to_numpy()).all() and len(stats) == 77
    return stats


def _summaries(period, subset, stats, groups, trust):
    out = []
    for label in [*LABELS, "Overall"]:
        take = groups.eq(label) if label in LABELS else np.ones(len(stats), bool)
        x = stats[take]
        row = dict(
            period=period,
            subset=subset,
            difficulty=label,
            sites=len(x),
            trusts=trust[take].nunique(),
            slots=x.slots.sum(),
            min_slots=x.slots.min(),
            median_crps_pct=x.crps_pct.median(),
            sites_beat_weekly=(x.mae_pct < x.weekly_mae_pct).sum(),
        )
        row.update(x.drop(columns=["slots", "mean_pct"]).mean().to_dict())
        out.append(row)
    return out


def _stability(label, earlier, later, groups, trust, include=None):
    """Leave a trust out after defining strata. Re-score without changing the labels."""
    if include is None:
        include = np.ones(len(groups), bool)

    def score(keep):
        low = groups.eq(LABELS[0]) & keep
        high = groups.eq(LABELS[-1]) & keep
        assert low.sum() and high.sum()
        return [
            spearmanr(earlier[keep], later[keep]).statistic,
            later[high].mean() - later[low].mean(),
        ]

    full = score(include)
    delete = np.array([score(include & trust.ne(name)) for name in trust[include].unique()])
    return dict(
        comparison=label,
        sites=include.sum(),
        trusts=trust[include].nunique(),
        rank_correlation=full[0],
        omit_trust_min_rank=delete[:, 0].min(),
        omit_trust_max_rank=delete[:, 0].max(),
        later_high_minus_low_pp=full[1],
        omit_trust_min_gap=delete[:, 1].min(),
        omit_trust_max_gap=delete[:, 1].max(),
    )


def run():
    # Keep the grouping fixed before accessing the held-out model or trust data.
    pre = _slots(pre=True, details=True)
    classes = _classify(pre)
    groups = classes.set_index("j").difficulty
    test = _slots(pre=False, details=True)
    assert pre.day.max() < test.day.min() - np.timedelta64(1, "D")
    trust = (
        pd.read_csv(PANEL / "roster.csv", usecols=["j", "trust"])
        .set_index("j")
        .trust.sort_index()
        .str.strip()
    )
    summaries = []
    tables = {}
    for period, slots in [("pre_test", pre), ("held_out", test)]:
        complete = slots.groupby(["j", "day"]).j.transform("size").eq(48)
        for subset, sel in [
            ("all", slots),
            ("weekday", slots[~slots.weekend]),
            ("weekend", slots[slots.weekend]),
            ("complete_days", slots[complete]),
        ]:
            stats = _sites(sel)
            tables[period, subset] = stats
            summaries.extend(_summaries(period, subset, stats, groups, trust))
    old = tables["pre_test", "all"]
    new = tables["held_out", "all"]
    np.testing.assert_allclose(old.crps_pct, classes.pre_crps_pct)
    # Check scores against the existing benchmark summaries.
    checks = pd.read_csv(PANEL / "scores/scores.csv")
    v = checks[checks.lead.eq(1)].set_index("model")
    for col, reference in [("crps_pct", "crps"), ("mae_pct", "ae"), ("bias_pct", "bias")]:
        np.testing.assert_allclose(new[col].mean(), v.loc[ARM, reference], atol=1e-8)
    np.testing.assert_allclose(
        new.weekly_mae_pct.mean(), v.loc["weekly_persistence", "ae"], atol=1e-7
    )
    np.testing.assert_allclose(test.coverage80_pct.mean(), v.loc[ARM, "cover80"])
    include = (old.slots >= 0.9 * 48 * pre.day.nunique()) & (
        new.slots >= 0.9 * 48 * test.day.nunique()
    )
    checks = [
        _stability("crps", old.crps_pct, new.crps_pct, groups, trust),
        _stability("crps_90pct_support", old.crps_pct, new.crps_pct, groups, trust, include),
        _stability(
            "crps_period_specific_scale", old.crps_local_pct, new.crps_local_pct, groups, trust
        ),
        _stability(
            "weekly_mae_across_periods", old.weekly_mae_pct, new.weekly_mae_pct, groups, trust
        ),
        _stability("pre_crps_to_held_weekly_mae", old.crps_pct, new.weekly_mae_pct, groups, trust),
    ]
    for subset in ["weekday", "weekend", "complete_days"]:
        checks.append(
            _stability(
                "crps_" + subset,
                tables["pre_test", subset].crps_pct,
                tables["held_out", subset].crps_pct,
                groups,
                trust,
            )
        )
    # Re-ranking on held-out CRPS is a diagnostic only, never used for scoring by group.
    later_rank = pd.qcut(new.crps_pct, 3, labels=LABELS)
    transition = pd.crosstab(groups, later_rank, rownames=["earlier"], colnames=["later"])
    assert transition.to_numpy().sum() == 77
    DEST.mkdir(parents=True, exist_ok=True)
    outputs = {
        "scores": pd.DataFrame(summaries),
        "stability": pd.DataFrame(checks),
        "transitions": transition.reset_index(),
    }
    for key, table in outputs.items():
        assert table.notna().all().all()
        table.to_csv(DEST / f"{key}.csv", index=False, float_format="%.8g")
    print(outputs["scores"].query("subset=='all'").round(3).to_string(index=False))
    print(outputs["stability"].round(3).to_string(index=False))
    print(transition.to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
