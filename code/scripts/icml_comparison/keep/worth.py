"""What the midnight update is worth by time of day, in large misses and in energy (practice/PROTOCOL.md, study Q).

    python -B worth.py [--sources sense uci]

No model is fitted. The script reads the forecasts that study O kept for the model trained at 16:30 (`keep/main`, four
repetitions of five folds) and pools them as the headline numbers of the paper are pooled: in-sample losses are the mean of
the three fits that trained on a target, held-out losses come from the fit that held it out, later dates are the mean of the
five fits. Intervals use the draws of the published ones (recall/issue_summary.py). Only aggregates are written.

    tables/worth_blocks.csv   benefit of the update and bias in four blocks of six hours of the target day, and over the day
    tables/worth_steps.csv    the same benefits for each half hour of the target day
    tables/worth_misses.csv   later dates: large misses, mean absolute error of the median, energy
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/recall"))
import forecast_transfer as ft  # noqa: E402
import issue_summary as summ  # noqa: E402
from keep import CENTRE, MASS  # noqa: E402

MAIN = ROOT / "results/experiments/icml_comparison/keep/main"
TABLES = ROOT / "results/experiments/icml_comparison/keep/tables"
BLOCKS = ("00:00 to 06:00", "06:00 to 12:00", "12:00 to 18:00", "18:00 to 24:00", "whole day")
LARGE = 20.0  # a large miss: the median forecast is off by more than this share (%) of the mean load of the series


def crps_steps(q, y):
    """CRPS of the nine sorted deciles for every lead. q: (origins, targets, 9, leads), y: (targets, leads)."""
    s = np.sort(q.astype(np.float64), -2)
    return ((np.abs(s - y[:, None, :]) - s * CENTRE) * MASS).sum(-2)


def blocks(x):
    """Means over the four quarters of the day and over the day, followed by the 48 half hours. x: (..., 48)."""
    return np.concatenate([x.reshape(*x.shape[:-1], 4, 12).mean(-1), x.mean(-1, keepdims=True), x], -1)


def collect(src, n, nf, y, norm, y_later, scale):
    """Per repetition: in-sample and held-out CRPS of the earlier targets and the measures of the later ones."""
    fit, held, later, miss = [], [], [], []
    y_s, yl_s = y * (100 / norm)[:, None], y_later * (100 / scale)[:, None]
    for rep in range(ft.REPEATS):
        a, b = np.zeros((n, 2, 53)), np.zeros((n, 2, 53))
        c, m = np.zeros((nf, 2, 53)), np.zeros((nf, 2, 2))
        for i in range(5):
            train, val, test, _ = ft.design(n // 2, rep, i)
            name = f"{src}-r{rep}-f{i}-incumbent.npz"
            with np.load(MAIN / "forecasts" / name) as f:
                cols = np.searchsorted(f["cutoffs"], (336, 351))
                assert np.array_equal(f["cutoffs"][cols], [336, 351])
                cr = crps_steps(f["q"] * (100 / norm)[None, :, None, None], y_s)  # origins, targets, leads
                np.testing.assert_allclose(cr.mean(-1).T, f["s"][:, cols, 0], rtol=2e-4, atol=2e-5)
                ql = f["q16_later"].astype(np.float64)
                cl = crps_steps(ql, yl_s)
                np.testing.assert_allclose(cl.mean(-1).mean(1), f["s_later"][:, cols, 0].mean(0), rtol=2e-4)
            with np.load(MAIN / "folds" / name) as f:
                assert np.array_equal(f["train"], train) and np.array_equal(f["test"], test)
            t, h = train.repeat(2), test.repeat(2)
            cb = blocks(cr).transpose(1, 0, 2)  # targets, origins, blocks
            a[t] += cb[t] / 3
            b[h] += cb[h]
            c += blocks(cl).transpose(1, 0, 2) / 5
            err = np.abs(yl_s[None] - ql[:, :, 4, :])  # origins, later targets, leads, in % of the mean load
            m[..., 0] += (err > LARGE).mean(-1).T / 5
            m[..., 1] += err.mean(-1).T / 5
        fit.append(a)
        held.append(b)
        later.append(c)
        miss.append(m)
    return np.stack(fit), np.stack(held), np.stack(later), np.stack(miss)


def interval(v, runs=ft.REPEATS):
    """Pooled value and 95% interval from the estimators of issue_summary: pooled, one per repetition, then the draws."""
    lo, hi = np.percentile(v[1 + runs :], [2.5, 97.5])
    return dict(value=v[0], lo=lo, hi=hi)


def cut(a, b):
    return 100 * (1 - b / a)


def study(src):
    _, _, _, group, day = ft.ordered(src)
    _, jf, _, gf, df = ft.later(src)
    g, d = group.repeat(2), day.ravel()
    with np.load(MAIN / f"{src}-targets.npz") as f:
        y, norm, y_later, scale = (f[k].astype(np.float64) for k in ("y", "norm", "y_later", "scale"))
    n, nf = len(g), len(jf)
    assert y.shape == (n, 48) and y_later.shape == (nf, 48)
    fit, held, later, miss = collect(src, n, nf, y, norm, y_later, scale)
    rows, half = [], []
    for k in range(fit.shape[-1]):
        z = summ.estimators(np.concatenate([fit[..., k], held[..., k]], 2), g, d)  # in-sample s, t, held out s, t
        a, b, x, w = z.T
        zl = summ.estimators(later[..., k], gf, df)
        for metric, v in (("in_sample", cut(a, b)), ("held_out", cut(x, w)), ("bias", 100 * ((x - a) - (w - b)) / x), ("later", cut(*zl.T))):
            if k < len(BLOCKS):
                rows.append(dict(src=src, block=BLOCKS[k], metric=metric, **interval(v)))
            else:
                half.append(dict(src=src, half_hour=k - len(BLOCKS), metric=metric, **interval(v)))
    # later dates: large misses and absolute error of the median, early forecast (0) and update (1)
    zm = summ.estimators(miss.reshape(ft.REPEATS, nf, 4), gf, df)
    s0, e0, s1, e1 = zm[:, 0], zm[:, 1], zm[:, 2], zm[:, 3]
    out = [
        dict(src=src, measure="large_miss_share_early_pct", **interval(100 * s0)),
        dict(src=src, measure="large_miss_share_update_pct", **interval(100 * s1)),
        dict(src=src, measure="large_miss_reduction_pct", **interval(cut(s0, s1))),
        dict(src=src, measure="median_error_reduction_pct", **interval(cut(e0, e1))),
        dict(src=src, measure="reduction_misses_minus_error_points", **interval(cut(s0, s1) - cut(e0, e1))),
    ]
    # weighted by energy: the same error in kWh, so that large series count for more
    ze = summ.estimators(miss[..., 1] * scale[None, :, None], gf, df)
    out.append(dict(src=src, measure="abs_error_reduction_kwh_weighted_pct", **interval(cut(ze[:, 0], ze[:, 1]))))
    # energy: absolute error of the median in kWh a year, summed over the series (mean day of each series times 365)
    e = miss[..., 1].mean(0) * scale[:, None] / 100 * 48  # later targets, origins: kWh a day
    ids = np.unique(jf, return_inverse=True)[1]
    per_day = np.column_stack([np.bincount(ids, weights=col) / np.bincount(ids) for col in (e[:, 0], e[:, 1], y_later.sum(1))])
    year = per_day.sum(0) * 365 / 1e6
    out += [
        dict(src=src, measure="series", value=len(np.unique(jf))),
        dict(src=src, measure="use_gwh_a_year", value=year[2]),
        dict(src=src, measure="abs_error_early_gwh_a_year", value=year[0]),
        dict(src=src, measure="abs_error_update_gwh_a_year", value=year[1]),
        dict(src=src, measure="abs_error_removed_mwh_a_year", value=1000 * (year[0] - year[1])),
        dict(src=src, measure="abs_error_early_share_of_use_pct", value=100 * year[0] / year[2]),
        dict(src=src, measure="abs_error_reduction_energy_weighted_pct", value=cut(year[0], year[1])),
    ]
    removed = np.sort(per_day[:, 0] - per_day[:, 1])[::-1]
    out.append(dict(src=src, measure="share_of_removed_error_in_four_largest_contributions_pct", value=100 * removed[:4].sum() / removed.sum()))
    return rows, half, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", choices=ft.SOURCES, default=list(ft.SOURCES))
    cfg = ap.parse_args()
    parts = [study(src) for src in cfg.sources]
    TABLES.mkdir(parents=True, exist_ok=True)
    b = pd.DataFrame([r for p in parts for r in p[0]])
    h = pd.DataFrame([r for p in parts for r in p[1]])
    m = pd.DataFrame([r for p in parts for r in p[2]])
    b.to_csv(TABLES / "worth_blocks.csv", index=False, float_format="%.6g")
    h.to_csv(TABLES / "worth_steps.csv", index=False, float_format="%.6g")
    m.to_csv(TABLES / "worth_misses.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print(b.pivot(index=["src", "block"], columns="metric", values="value").round(2).to_string())
    print(m.round(3).to_string())
