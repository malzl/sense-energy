"""Shared scores and style of Fig. 4, first proof (brief ``../forecasting.md``, section 1).

Scores are recomputed from the archived 13-level test forecasts of the v2 benchmark
(``results/experiments/hospital_forecast_v2/forecasts/dNN/<model>.npy``) with the article's recipe:
per scored half-hour the CRPS of the piecewise-linear quantile function (``score.crps13``) on the
eligible test cases of each lead (``score.test_cases``, ``score.Panel``: original readings, clock-change
days excluded), divided by the site's fixed pre-test mean half-hourly import (``roster.scale_kwh``),
averaged within site and then over sites with equal weight, in percent.

Intervals: 95 %, from 3,999 resamples of the common 14-day calendar blocks of the test period
(multinomial block weights, seed 413, the draws of ``score.Panel.paired``), the same draws for all
sites and models at a lead. A mean's pointwise interval resamples that model's block sums; a paired
interval resamples the block sums of the difference. These are confidence intervals of an
equal-site mean conditional on the fitted models and observed sites, not predictive intervals.

Cache: ``cache/sums_dNN.parquet`` holds block x site sums (roster column ``j`` only, an array
position) and, at one day ahead, counts at or below each quantile for the models of panels a and d.
Nothing with a site code, trust or location leaves this folder; ``out/`` holds anonymous summaries.

Style: the draft's ``_nature`` and ``_benchmark`` (``results/papers/clinical_forecasting/focused/
figure_code``), imported read-only; bytecode is not written there and ``N.OUT`` is ``./out``.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
STYLE = ROOT / "results/papers/clinical_forecasting/focused/figure_code"
for _p in (STYLE, ROOT / "code/src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _benchmark as B  # noqa: E402
import _nature as N  # noqa: E402

N.OUT = HERE / "out"
B.CACHE = HERE / "cache"  # B.block_sums is never called; this keeps any write in this folder
CACHE = HERE / "cache"
V2 = ROOT / "results/experiments/hospital_forecast_v2"
V2_CODE = ROOT / "code/scripts/hospital_forecast_v2"
PROFILES = ROOT / "results/experiments/clinical_review/profiles"
REVISION = PROFILES / "revision"

LEADS = (1, 2, 7, 14)  # archived leads; 14 is scored for the notes only (supplement)
DRAWN_LEADS = (1, 2, 7)
DRAWS, SEED, BLOCK_DAYS = 3999, 413, 14

REFERENCE = "large_c32768_none"
A_MODELS = ["weekly_analogue", "kde_holiday", "lgb_long_refit", REFERENCE]  # a and d
B_MODELS = ["large_c672_none", "large_c8192_none", "base_c32768_none"]  # b, against REFERENCE
C_MODEL = "lgb_long_refit"  # c, against REFERENCE
EXTRA = ["last_reading", "weekly_persistence", "climatology", "lgb_long"]  # checks only
KEYS = EXTRA + A_MODELS + B_MODELS
NAME = {  # names of Table 1 and Supplementary Table 3
    "last_reading": "Latest reading",
    "weekly_persistence": "Same weekday and time",
    "climatology": "Climatology",
    "weekly_analogue": "Weighted mean over eight weeks",
    "kde_holiday": "Kernel density with holidays as Sundays",
    "lgb_long": "LightGBM, 52 weeks and calendar, fitted once",
    "lgb_long_refit": "LightGBM, refitted every 28 days",
    "large_c672_none": "Chronos-3 Large, 672 half-hours",
    "large_c8192_none": "Chronos-3 Large, 8,192 half-hours",
    "base_c32768_none": "Chronos-3 Base, 32,768 half-hours",
    REFERENCE: "Chronos-3 Large, meter readings alone",
}
COLOUR = {
    "weekly_analogue": N.ROLE["rule"],
    "kde_holiday": N.ROLE["statistical"],
    "lgb_long_refit": N.ROLE["trained"],
    REFERENCE: N.ROLE["foundation"],
    **B.CHRONOS_SHADES,
}
LABELS = {  # local axis wording (the brief's terms: grid demand, target day)
    "crps": "CRPS (% of mean grid demand)",
    "target_day": "Target day after the issue day",
    "difference": "Difference in CRPS (percentage points)",
    "quantile_level": N.LABELS["quantile_level"],
    "excess": "Observed minus nominal share (percentage points)",
}


def _v2():
    """The v2 ``common`` and ``score`` modules from their own folder."""
    sys.path.insert(0, str(V2_CODE))
    try:
        return importlib.import_module("common"), importlib.import_module("score")
    finally:
        sys.path.remove(str(V2_CODE))


def forecast(lead: int, key: str) -> Path:
    return V2 / "forecasts" / f"d{lead:02d}" / f"{key}.npy"


def _stamp(lead: int) -> dict:
    return {
        k: (forecast(lead, k).stat().st_size, forecast(lead, k).stat().st_mtime_ns) for k in KEYS
    }


def _compute(lead: int) -> pd.DataFrame:
    common, score = _v2()
    a, roster = common.load_panel()
    cases = score.test_cases(lead)
    panel = score.Panel(cases, a, roster, block_days=BLOCK_DAYS)
    blocks = np.unique(panel.block)
    nb, ns = len(blocks), panel.sites.max() + 1
    cell = np.searchsorted(blocks, panel.block) * ns + panel.site

    def per_cell(weights=None):
        s = np.bincount(cell, weights=weights, minlength=nb * ns).reshape(nb, ns)
        return s[:, panel.sites].ravel()

    bb, jj = np.meshgrid(np.arange(nb), panel.sites, indexing="ij")
    base = dict(lead=lead, block=bb.ravel(), j=jj.ravel(), n=per_cell())
    frames = []
    for key in KEYS:
        q = np.load(forecast(lead, key), mmap_mode="r")
        assert len(q) == len(cases), (lead, key, len(q), len(cases))
        qq = q[panel.mask].astype("float64")
        assert np.isfinite(qq).all() and (np.diff(qq, axis=1) >= -1e-6).all(), key
        v = score.crps13(panel.y, qq)
        cols = dict(base, model=key, statistic="crps", level=np.nan, sum=per_cell(v / panel.scale))
        frames.append(pd.DataFrame(cols))
        if lead == 1 and key in A_MODELS:
            for k, level in enumerate(common.LEVELS):
                below = (panel.y <= qq[:, k]).astype(float)
                frames.append(
                    pd.DataFrame(dict(cols, statistic="below", level=level, sum=per_cell(below)))
                )
            lo, hi = qq[:, 1], qq[:, 11]  # 10th and 90th percentiles
            assert np.allclose(common.LEVELS[[1, 11]], [0.1, 0.9])
            inside = ((lo <= panel.y) & (panel.y <= hi)).astype(float)
            frames.append(pd.DataFrame(dict(cols, statistic="inside80", sum=per_cell(inside))))
            frames.append(pd.DataFrame(dict(cols, statistic="width80_kwh", sum=per_cell(hi - lo))))
            frames.append(
                pd.DataFrame(
                    dict(cols, statistic="width80_scaled", sum=per_cell((hi - lo) / panel.scale))
                )
            )
        print(
            f"  d{lead:02d} {key}: {100 * np.mean(v / panel.scale):.3f} (pooled scaled)", flush=True
        )
    out = pd.concat(frames, ignore_index=True)
    stamp = _stamp(lead)
    out["file_size"] = out.model.map({k: v[0] for k, v in stamp.items()}).astype("int64")
    out["file_mtime_ns"] = out.model.map({k: v[1] for k, v in stamp.items()}).astype("int64")
    out["slots"] = len(panel.y)
    return out


def sums(lead: int) -> pd.DataFrame:
    """Cached block x site sums (recomputed if any forecast file changed)."""
    path = CACHE / f"sums_d{lead:02d}.parquet"
    if path.exists():
        d = pd.read_parquet(path)
        seen = d.groupby("model")[["file_size", "file_mtime_ns"]].first()
        if set(seen.index) == set(KEYS) and all(
            (seen.loc[k, "file_size"], seen.loc[k, "file_mtime_ns"]) == v
            for k, v in _stamp(lead).items()
        ):
            return d
    print(f"scoring lead {lead}", flush=True)
    CACHE.mkdir(exist_ok=True)
    d = _compute(lead)
    d.to_parquet(path, index=False)
    return d


def matrix(lead: int, key: str, statistic: str = "crps", level: float | None = None):
    """(blocks x sites) sums, (blocks x sites) slot counts and the site columns j."""
    d = sums(lead)
    m = d.model.eq(key) & d.statistic.eq(statistic)
    if level is not None:
        m &= np.isclose(d.level, level)
    part = d[m]
    s = part.pivot(index="block", columns="j", values="sum")
    n = part.pivot(index="block", columns="j", values="n")
    return s.to_numpy(), n.to_numpy(), s.columns.to_numpy()


def weights(n_blocks: int) -> np.ndarray:
    return np.random.default_rng(SEED).multinomial(
        n_blocks, np.full(n_blocks, 1 / n_blocks), size=DRAWS
    )


def _boot(s, n):
    w = weights(len(s))
    ss, nn = w @ s, w @ n
    ok = (nn > 0).all(axis=1)
    return 100 * np.mean(ss[ok] / nn[ok], axis=1), int(ok.sum())


def mean_ci(lead: int, key: str, statistic: str = "crps", level: float | None = None) -> dict:
    """Equal-site mean (percent of the site ratio) with its pointwise 95 % interval."""
    s, n, sites = matrix(lead, key, statistic, level)
    boot, ok = _boot(s, n)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    est = 100 * float(np.mean(s.sum(0) / n.sum(0)))
    return dict(
        lead=lead,
        model=key,
        mean=est,
        lo=float(lo),
        hi=float(hi),
        draws=ok,
        blocks=len(s),
        sites=len(sites),
    )


def paired(lead: int, a: str, b: str, columns=None):
    """Difference a - b in CRPS points: summary with paired 95 % interval, and per-site values.

    ``columns``: optional boolean mask over sites (a subgroup; same block draws)."""
    sa, n, sites = matrix(lead, a)
    sb, nb_, sites_b = matrix(lead, b)
    assert np.array_equal(n, nb_) and np.array_equal(sites, sites_b)
    s = sa - sb
    if columns is not None:
        s, n, sites = s[:, columns], n[:, columns], sites[columns]
    site = s.sum(0) / n.sum(0)
    boot, ok = _boot(s, n)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    summary = dict(
        lead=lead, a=a, b=b, mean=100 * float(site.mean()), lo=float(lo), hi=float(hi), draws=ok,
        blocks=len(s), sites=len(site), sites_b_better=int((site > 0).sum()), sites_a_better=int((site < 0).sum()),
    )  # fmt: skip
    return summary, pd.DataFrame(dict(j=sites, change=100 * site))


def pooled_share(lead: int, key: str, statistic: str, level: float | None = None) -> float:
    """Share over all scored half-hours (pooled, not site-weighted), in percent."""
    s, n, _ = matrix(lead, key, statistic, level)
    return 100 * float(s.sum() / n.sum())


def site_groups() -> pd.Series:
    return B.site_groups()


def save(fig, name: str, data: pd.DataFrame) -> None:
    N.save(fig, name, data=data)


# --------------------------------------------------------------------------- #
# Layout: a full width; b, c and d in one row of thirds with common margins so their axes align.
# --------------------------------------------------------------------------- #
A_HEIGHT = 58.0
ROW_HEIGHT = 74.0
ROW_LEGEND_ROWS = 4  # b and d carry keys of four entries; c names its columns on the axis
DIFF_TICKS = (-1, 0, 1, 2, 5)
DIFF_LIMITS = (-1.6, 6.4)  # shared by b and c (inverse hyperbolic sine scale, B.transform)


def row_panel():
    return N.panel("third", ROW_HEIGHT, legend_rows=ROW_LEGEND_ROWS)


def diff_axis(ax) -> None:
    """y-axis of b and c: differences from Chronos-3 Large (32,768 half-hours) in points."""
    ax.set_yticks(B.transform(DIFF_TICKS), [f"{t:g}".replace("-", "\u2212") for t in DIFF_TICKS])
    ax.set_ylim(*B.transform(DIFF_LIMITS))
    ax.set_ylabel(B.two_lines(LABELS["difference"]))


def fits(fig, artist) -> None:
    """Assert a legend or text stays inside its figure (print-size check)."""
    fig.canvas.draw()
    box = artist.get_window_extent(fig.canvas.get_renderer())
    w, h = fig.canvas.get_width_height()
    assert box.x0 >= -0.5 and box.x1 <= w + 0.5 and box.y0 >= -0.5, (box, w, h)
