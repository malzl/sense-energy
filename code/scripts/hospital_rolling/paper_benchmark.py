"""Reproduce the rows of Table 1 from completed local scores for Figures 4 and 5.

Run after paper_high_demand.py for the daily benchmark. Use --audit on the
scoring host to independently reproduce weekly CRPS intervals. The other
cadences keep the original layout until high-demand scores are supplied.
"""

import argparse

import numpy as np
import pandas as pd
from brief_scores import ROOT, UNIVARIATE, confidence, load, path_for

LABELS = {
    "cpu_latest": "Latest reading",
    "cpu_lastweek": "Previous week",
    "cpu_ewma": "Eight-week weighted mean",
    "cpu_climatology": "Climatology",
    "cpu_sarima": "Seasonal autoregression",
    "cpu_kde": "Kernel density",
    "cpu_uni": "LightGBM",
    "c2": "Chronos-2",
    "base": "Chronos-3 Base",
    "large": "Chronos-3 Large",
}


def weekly_interval(panel, key, hours, scores):
    anchors = panel["anchors"]
    sums = np.zeros((len(anchors), 77, 1, 1, 2))
    for i, anchor in enumerate(anchors):
        for offset in range(0, 48, 2 * hours):
            with np.load(path_for(key, anchor, offset)) as data:
                np.testing.assert_array_equal(data["split"], panel["split"])
                assert data["origin"].item() == anchor + offset
                loss = data["crps"]
            assert loss.shape == (77, 336)
            sums[i, :, 0, 0, 0] += np.isfinite(loss).sum(axis=1)
            sums[i, :, 0, 0, 1] += np.nansum(loss, axis=1, dtype=float)
    n, total = sums.sum(axis=0)[:, 0, 0].T
    assert n.sum() == scores.forecasts and (n > 0).all()
    np.testing.assert_allclose(100 * (total / n).mean(), scores.crps_pct, rtol=1e-7)
    return 100 * confidence(anchors, sums)[:, 0, 0]


def main(hours, audit=False):
    bench = pd.read_csv(ROOT / f"{hours}h" / "benchmark.csv")
    assert set(bench.method) == set(LABELS) == UNIVARIATE
    assert bench.refresh_hours.eq(hours).all() and bench.period.eq("test").all()
    assert bench.test_start.eq("2025-04-01").all() and bench.test_end.eq("2026-05-08").all()
    panel = load("main") if audit or hours != 24 else None
    if hours == 24:
        high = pd.read_csv(ROOT / "24h" / "benchmark_by_service.csv")
        high = high.query("service=='All' and lead_window=='week'").set_index(
            "method", verify_integrity=True
        )
        assert high.refresh_hours.eq(24).all() and high.period.eq("test").all()
        assert set(high.index) == set(LABELS)
    rows = []
    for key, name in LABELS.items():
        b = bench.loc[bench.method.eq(key)].set_index("lead_window", verify_integrity=True)
        week = b.loc["week"]
        tail = ""
        if hours == 24:
            row = high.loc[key]
            assert row.forecasts == week.forecasts
            np.testing.assert_allclose(row.crps_pct, week.crps_pct, rtol=1.0e-7)
            lo, hi = row.crps_lo95, row.crps_hi95
            if audit:
                np.testing.assert_allclose(
                    [lo, hi], weekly_interval(panel, key, hours, week), rtol=1.0e-7
                )
            tail = f"& {row.twcrps95_pct:.2f} [{row.twcrps95_lo95:.2f}, {row.twcrps95_hi95:.2f}] "
            if key == "cpu_ewma":
                name = "Weighted mean (8 weeks)"
        else:
            lo, hi = weekly_interval(panel, key, hours, week)
        assert lo <= week.crps_pct <= hi
        rows.append(
            f"{name} & {b.loc['day_1', 'crps_pct']:.2f} & {b.loc['day_7', 'crps_pct']:.2f} "
            f"& {week.crps_pct:.2f} [{lo:.2f}, {hi:.2f}] {tail}& {week.mae_pct:.2f} "
            f"& {week.coverage80_pct:.2f} & {week.width80_pct:.2f}" + r"\\"
        )
    print("\n".join(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=[6, 12, 24], default=24)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    main(args.hours, args.audit)
