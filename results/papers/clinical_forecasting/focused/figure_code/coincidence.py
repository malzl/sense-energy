"""Fig. 6a (float fig_trusts): how far the coincident peak of each trust fell below the sum of
its sites' daily peaks, one distribution per trust.

Quantity (the draft's, ``hierarchy/compute.py``): on each scored trust-day, the gap
100 x (1 - coincident peak / sum of the site daily peaks), where the coincident peak is the
largest of the 48 half-hourly sums of the participating sites' imports. 1,924 trust-days at
71 sites in 12 trusts (64-289 days per trust).

Left: one distribution per trust (violin, one point per trust-day, median tick), trusts ordered
by the number of participating sites and labelled only by that number; gaps separate the three
size classes of the draft (2, 3-6, 7-16 sites). Right: the published means with 95% intervals
(``hierarchy/sample.csv``: mean over trusts of each trust's mean gap, trusts weighted equally;
3,999 resamples of 14-day blocks) for each size class and for all 12 trusts. Dashed line: the
mean over all trusts (6.2%).

Data: the per-trust-day gaps are not archived, so ``trust_days`` recomputes them exactly as
``hierarchy/compute.py`` does (same cases, roster and observed imports; no forecasts needed) and
caches them in ``cache/coincidence_trust_days.csv`` (anonymous: trust ordinal, size, day index).
The script asserts that the recomputed means and intervals equal ``hierarchy/sample.csv``.

Encoding: trusts are neutral greys (``N.TRUST``), never a hue; no site-group colours (a trust
mixes site groups). Means are ``N.MEAN_MARKER`` on ``N.INTERVAL``.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fig45 as F  # noqa: E402
import _nature as N  # noqa: E402

HIER = N.DRAFT / "hierarchy"
V2 = N.ROOT / "results/experiments/hospital_forecast_v2"
CACHE = N.HERE / "cache/coincidence_trust_days.csv"
ORIGIN = pd.Timestamp("2025-06-01")  # first test date (compute.ORIGIN)
DONORS = 28  # earlier joint dates needed before a trust-day is scored (compute.K)
DAYS = 342  # test dates (compute.N)
SEED = 413  # hierarchy/_paths.SEED
# Size classes of the draft: key in sample.csv -> (tick label, test on the number of sites).
CLASSES = {
    "2": ("2", lambda n: n == 2),
    "3–6": ("3–6", lambda n: (n >= 3) & (n <= 6)),
    "7–16": ("7–16", lambda n: n >= 7),
}
SUMMARY = {**{k: v[0] for k, v in CLASSES.items()}, "all": "all"}
# Local wording (no LABELS key for this axis yet; the long LABELS["peak_gap"] does not fit a
# 39 mm vertical axis): two lines, same quantity.
YLABEL = "Sum of site peaks minus\ncoincident peak (% of sum)"
GROUP_GAP = 0.7  # extra space between size classes (category units)
INK = N.TRUST["ink"]


def trust_days() -> pd.DataFrame:
    """Gap on every scored trust-day, recomputed as in ``hierarchy/compute.collect``."""
    if CACHE.exists():
        return pd.read_csv(CACHE)
    cases = pd.read_parquet(V2 / "cases/d01.parquet")
    cases["row"] = np.arange(len(cases))
    roster = pd.read_csv(V2 / "roster.csv")
    groups = [g.sort_values("j") for _, g in roster.groupby("trust") if len(g) > 1]
    with np.load(V2 / "panel.npz") as a:
        y = a["y"]
    parts = []
    for r, g in enumerate(groups):
        subset = cases[
            cases.j.isin(g.j) & cases.eligible & cases.observed.eq(48) & ~cases.clock_change
        ]
        table = subset.pivot(index="day", columns="j", values="row").reindex(columns=g.j).dropna()
        rows = table.to_numpy(dtype=int)
        first = cases["first"].to_numpy()[rows[:, 0]]
        assert np.all(cases["first"].to_numpy()[rows] == first[:, None])
        sites = cases.j.to_numpy()[rows[0]]
        day = (pd.DatetimeIndex(cases.day.to_numpy()[rows[:, 0]]) - ORIGIN).days.to_numpy()
        test = day >= 0
        t = day[test]
        stop = np.searchsorted(t, t - 2, side="right")
        current = np.flatnonzero(stop >= DONORS)
        target = y[first[:, None, None] + np.arange(48), sites[None, :, None]].astype("float64")
        observed = target[test][current]
        peaks = observed.max(-1).sum(axis=1)
        coincident = observed.sum(axis=1).max(-1)
        assert np.all(coincident <= peaks + 1e-6) and np.all(peaks > 0)
        parts.append(
            pd.DataFrame(
                dict(group=r, sites=len(g), day=t[current], gap=100 * (1 - coincident / peaks))
            )
        )
    d = pd.concat(parts, ignore_index=True)
    # Anonymous trust ordinal: by number of sites, ties by number of scored days (not by result).
    size = d.groupby("group").agg(sites=("sites", "first"), days=("gap", "size"))
    order = size.sort_values(["sites", "days"], kind="stable").index
    d["trust"] = d.group.map({g: k + 1 for k, g in enumerate(order)})
    d = d.drop(columns="group").sort_values(["trust", "day"])[["trust", "sites", "day", "gap"]]
    CACHE.parent.mkdir(exist_ok=True)
    d.to_csv(CACHE, index=False, float_format="%.10g")
    return d


def published(d: pd.DataFrame) -> pd.DataFrame:
    """Means and 95% intervals of hierarchy/sample.csv, checked against a recomputation with the
    estimator and resampling of ``hierarchy/compute.py`` (bootstrap, report)."""
    sample = pd.read_csv(HIER / "sample.csv").iloc[0]
    wide = d.pivot(index="day", columns="trust", values="gap").reindex(range(DAYS))
    ns = d.groupby("trust").sites.first().reindex(wide.columns).to_numpy()
    nb = int(np.ceil(DAYS / 14))
    w = np.random.default_rng(SEED).multinomial(nb, np.ones(nb) / nb, size=3999)[
        :, np.arange(DAYS) // 14
    ]
    rows = []
    for key, test in {"all": lambda n: n > 0, **{k: v[1] for k, v in CLASSES.items()}}.items():
        a = wide.to_numpy()[:, test(ns)]
        mask = np.isfinite(a)
        den = w @ mask.astype(float)
        ok = np.all(den > 0, axis=1)
        draw = ((w[ok] @ np.nan_to_num(a)) / den[ok]).mean(axis=1)
        est = np.nanmean(a, axis=0).mean()
        lo, hi = np.quantile(draw, [0.025, 0.975])
        pub = [sample[f"diversity{s}_{key}"] for s in ("", "_lo", "_hi")]
        np.testing.assert_allclose([est, lo, hi], pub, atol=5e-8)
        rows.append(
            dict(
                group=key,
                trusts=int(test(ns).sum()),
                trust_days=int(mask.sum()),
                estimate=pub[0],
                lo=pub[1],
                hi=pub[2],
            )
        )
    out = pd.DataFrame(rows).set_index("group").loc[list(SUMMARY)]
    # The sentence of the results: "6.2% [5.9, 6.6]"; caption: 2.1%, 5.4% and 10.2%.
    assert [round(v, 1) for v in out.loc["all", ["estimate", "lo", "hi"]]] == [6.2, 5.9, 6.6]
    assert [round(v, 1) for v in out.estimate.iloc[:3]] == [2.1, 5.4, 10.2]
    assert (d.groupby("trust").size().between(64, 289)).all() and len(d) == 1924
    return out


def positions(sites: np.ndarray) -> np.ndarray:
    """x of each trust (ordered by size): consecutive, with a gap between size classes."""
    cls = np.select([CLASSES[k][1](sites) for k in CLASSES], [0, 1, 2])
    return np.arange(len(sites)) + GROUP_GAP * cls


def main():
    d = trust_days()
    summary = published(d)
    trusts = d.groupby("trust").sites.first()
    x = positions(trusts.to_numpy())
    top = 31.0
    assert d.gap.min() >= 0 and d.gap.max() < top

    fig, (ax, bx) = F.axes_row(
        "full", F.FIG6_ROW1, 2, left=16.0, gap=7.0, widths=[3.3, 1.0], legend_rows=1
    )
    for a in (ax, bx):
        N.style_axis(a, grid="y")
        N.reference(a, y=summary.loc["all", "estimate"])
    for k, (trust, _n) in enumerate(trusts.items()):
        v = d.loc[d.trust.eq(trust), "gap"].to_numpy()
        N.distribution(
            ax, x[k], v, INK, width=0.78, clip=(0.0, v.max()), seed=trust, point_size=1.5
        )
    ax.set_xticks(x, [str(n) for n in trusts])
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.set_xlabel("Trust, by number of participating sites")
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, 31, 10))
    ax.set_ylabel(YLABEL)

    xs = np.arange(len(summary)) + 0.5 * (summary.index == "all")  # "all" set apart
    for k, (_, r) in zip(xs, summary.iterrows(), strict=True):
        bx.plot([k, k], [r.lo, r.hi], **N.INTERVAL)
        bx.plot([k], [r.estimate], **N.MEAN_MARKER)
    bx.set_xticks(xs, [SUMMARY[g] for g in summary.index])
    bx.set_xlim(-0.6, xs[-1] + 0.6)
    bx.tick_params(axis="y", labelleft=False)
    bx.set_xlabel("Mean over trusts")

    handles = [
        (
            Patch(facecolor=INK, alpha=0.22, linewidth=0),
            Line2D([], [], ls="none", marker=".", ms=3.0, color=INK, alpha=0.7),
        ),
        Line2D([], [], color=INK, lw=N.LW["secondary"]),
        (Line2D([], [], **N.INTERVAL), Line2D([], [], **N.MEAN_MARKER)),
        Line2D([], [], **N.REFERENCE_LINE),
    ]
    labels = ["trust-days", "median", "mean and 95% CI", "mean of all trusts"]
    N.legend_below(fig, handles, labels)

    days = d.drop(columns="day").assign(
        kind="trust_day", label=d.sites.astype(str), x=x[d.trust.to_numpy() - 1]
    )
    means = summary.reset_index().assign(
        kind="published_mean", label=lambda t: t.group.map(SUMMARY)
    )
    N.save(fig, "coincidence", data=pd.concat([days, means], ignore_index=True))


if __name__ == "__main__":
    main()
