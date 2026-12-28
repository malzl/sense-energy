"""Supply the figure agent with audited inputs, never artwork or partial curves.

For a new cadence, run on the private scoring host only after each of the ten
meter-only configurations passes the April test. See figure_agent/current/.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from cadence_scores import OUT, SITE, path_for, window_labels
from grid import DEST, PRIV, load
from site_forecasts import UNIVARIATE, available, expected_counts, read_method
from summarise import confidence, publish

# isort: split
from estate_patterns import observed

ROOT = DEST.parent / "figure_agent" / "current" / "data"
LOCAL = PRIV / "figure_brief"
DRAW = ["cpu_lastweek", "cpu_ewma", "cpu_uni", "large"]
ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Bank holiday"]


def ready(minutes, a):
    return UNIVARIATE.issubset(dict(available(minutes, len(a["anchors"]))))


def reliability(key, minutes, counts):
    path = OUT / f"{key}_{minutes}.reliability.csv"
    f = pd.read_csv(path)
    assert f.period.eq("test").all() and f.test_start.eq("2025-04-01").all()
    np.testing.assert_array_equal(f.lead_h, np.arange(1, 337) / 2)
    np.testing.assert_array_equal(f.n, counts.sum(0))
    with np.load(SITE / f"{key}_{minutes}.npz") as src:
        p = src["p"]
    cols = [f"q{v:g}" for v in p]
    assert len(cols) == (21 if key == "c2" else 103)
    # Reliability in the frozen reports is pooled over eligible targets.
    # Recover the integer numerator from the displayed 8-significant-digit fractions.
    raw = f[cols].to_numpy() * f.n.to_numpy()[:, None]
    assert np.abs(raw - raw.round()).max() < 0.01
    empirical = raw.round().sum(0) / f.n.sum()
    assert np.all(np.diff(empirical) >= 0)
    return pd.DataFrame(
        dict(
            method=key,
            quantile_pct=100 * p,
            observed_pct=100 * empirical,
            deviation_pp=100 * (empirical - p),
            forecasts=f.n.sum(),
        )
    )


def reduce_issues(key, a, offsets, counts):
    """Trace the same cohort at every lead. Bootstrap original issue blocks."""
    anchors = a["anchors"]
    ids = (anchors - anchors.min()) // (14 * 48)
    blocks = np.zeros((ids.max() + 1, 77, 1, 7, 2))
    weekday = np.zeros((len(blocks), 77, 1, 8, 2))
    days = [set() for _ in ORDER]
    check_counts = np.zeros((77, 336), np.int64)
    for b, g in zip(anchors, ids, strict=True):
        for u in offsets:
            with np.load(path_for(key, b, u)) as f:
                assert f["origin"].item() == b + u
                np.testing.assert_array_equal(f["split"], a["split"])
                x = f["crps"].astype(float)
            ok = np.isfinite(x)
            check_counts += ok
            stats = np.stack([ok, np.nan_to_num(x)], axis=-1)
            blocks[g, :, 0] += stats.reshape(77, 7, 48, 2).sum(2)
            if key != "large":
                continue
            idx = b + u + np.arange(48)
            t = idx.clip(max=len(a["wall"]) - 1)
            label = np.where(a["holiday"][t], 7, a["weekday"][t])
            for k in np.unique(label):
                mask = (label == k) & ok[:, :48].any(0)
                days[k].update((idx[mask] // 48).tolist())
                weekday[g, :, 0, k] += stats[:, :48][:, mask].sum(1)
    np.testing.assert_array_equal(check_counts, counts)
    # Point estimates and CIs are derived from counts and sums, never averaged endpoints.
    block_starts = anchors.min() + np.arange(len(blocks)) * 14 * 48
    bounds = 100 * confidence(block_starts, blocks)[:, 0]
    totals = blocks.sum(0)[:, 0]
    site = 100 * totals[:, :, 1] / totals[:, :, 0]
    return site, bounds, weekday, days, block_starts


def calendar(weekday, days, ids, estate, x):
    data = []
    totals = weekday.sum(0)[:, 0]
    np.testing.assert_allclose(100 * totals[:, :, 1].sum(1) / totals[:, :, 0].sum(1), x, rtol=1e-7)
    assert len(days[7]) == 11
    for label in ["all", "acute", "other_inpatient", "other_clinical"]:
        group = (estate.group == label).to_numpy() if label != "all" else np.ones(77, bool)
        n, s = totals[group].transpose(2, 0, 1)
        assert np.all(n > 0)
        values = 100 * s / n
        lo, hi = 100 * confidence(ids, weekday[:, group])[:, 0]
        for k, day in enumerate(ORDER):
            v = values[:, k]
            data.append(
                dict(
                    service=label,
                    target_day=day,
                    sites=len(v),
                    distinct_dates=len(days[k]),
                    forecasts=int(n[:, k].sum()),
                    crps_pct=v.mean(),
                    site_q25=np.quantile(v, 0.25),
                    site_q75=np.quantile(v, 0.75),
                    lo95=lo[k],
                    hi95=hi[k],
                )
            )
    return pd.DataFrame(data)


def minimum_counts(frame):
    # A descriptive comparison on the same held-out observations. Preserve ties.
    pivot = frame.pivot(index=["lead_window", "site_j"], columns="method", values="crps_pct")
    assert pivot.shape == (8 * 77, len(UNIVARIATE)) and not pivot.isna().any().any()
    rows = []
    for lead, block in pivot.groupby(level=0):
        best = block.eq(block.min(axis=1), axis=0)
        ties = best.sum(axis=1) > 1
        absolute = np.sort(block.values, axis=1)
        margin = absolute[:, 1] - absolute[:, 0]
        n = best.loc[~ties].sum()
        assert n.sum() + ties.sum() == 77
        for model in [*n.index, "tie"]:
            rows.append(
                dict(
                    lead_window=lead,
                    method=model,
                    lowest_sites=int(ties.sum() if model == "tie" else n[model]),
                    candidates=block.shape[1],
                    sites=len(block),
                    median_gap_pp=np.median(margin),
                )
            )
    return pd.DataFrame(rows)


def build(minutes, a):
    labels = window_labels(a, minutes)
    assert labels["test_start"] == "2025-04-01" and labels["test_end"] == "2026-05-08"
    assert len(a["anchors"]) == 399 and ready(minutes, a)
    local = LOCAL / f"{minutes // 60}h"
    dest = ROOT / f"{minutes // 60}h"
    for path in [local, dest]:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    offsets = range(0, 48, minutes // 30)
    counts = sum(expected_counts(a, offsets))
    frames = []
    for key in sorted(UNIVARIATE):
        table = read_method(SITE / f"{key}_{minutes}.npz", key, a, counts, minutes)
        frames.append(table)
    frame = pd.concat(frames, ignore_index=True)
    metrics = [k for k in frame if k.endswith(("_pct", "_kw"))]
    grouped = frame.groupby(["method", "lead_window"])
    tab = grouped[metrics].mean().join(grouped.forecasts.sum()).reset_index()
    tab["levels"] = tab.method.map(frame.groupby("method").levels.first())
    fig = tab[tab.method.isin(DRAW)].copy()
    reliabilities = []
    for key in DRAW:
        site, ci, w, days, starts = reduce_issues(key, a, offsets, counts)
        block = frame[frame.method.eq(key)]
        ref = block.pivot(index="site_j", columns="lead_window", values="crps_pct")
        np.testing.assert_allclose(
            site, ref.loc[:, [f"day_{k}" for k in range(1, 8)]].values, rtol=1e-7
        )
        for k in range(7):
            ix = fig.method.eq(key) & fig.lead_window.eq(f"day_{k + 1}")
            fig.loc[ix, ["lo95", "hi95"]] = ci[:, k]
        reliabilities.append(reliability(key, minutes, counts))
    # DRAW ends with history-only Chronos-3 Large.
    assert key == "large"
    estate = observed().reset_index(drop=True)
    assert estate.floor_m2.notna().sum() == 62 and estate.chp.value_counts().to_dict() == {
        "Reported zero": 46,
        "Reported units": 11,
        "Unknown": 20,
    }
    np.testing.assert_array_equal(
        estate.group.map({"acute": 0, "other_inpatient": 1, "other_clinical": 2}), a["service"]
    )
    points = estate[["group", "floor_m2", "chp"]].copy()
    points["crps_pct"] = site[:, 0]
    points["crps_kw"] = site[:, 0] / 100 * 2 * a["scale"]
    # This paired building/error table must stay local even without identifiers.
    points = points.sample(frac=1, random_state=20261222).reset_index(drop=True)
    day = calendar(w, days, starts, estate, site[:, 0])
    fig4d = pd.concat(reliabilities, ignore_index=True)
    assert len(fig4d) == 412 and len(fig) == 32
    data = [
        (local, "fig5ab_buildings", points),
        (dest, "fig4abc_scores", fig),
        (dest, "fig4d_reliability", fig4d),
        (dest, "fig5c_calendar", day),
        (dest, "fig5d_lowest", minimum_counts(frame)),
        (dest, "benchmark", tab),
    ]
    for directory, name, df in data:
        if directory == dest:
            assert not {
                "site_j",
                "trust",
                "floor_m2",
                "chp",
                "postcode",
                "observed_kwh",
            }.intersection(df)
        out = df.assign(refresh_hours=minutes // 60, **labels)
        publish(out, directory / (name + ".csv"))
    print(
        "Verified",
        minutes,
        "minutes",
        len(a["anchors"]),
        "cycles",
        counts.sum(),
        "scores per method",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", nargs="+", type=int, choices=[6, 12, 24], default=[24])
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    a = load("main")
    for h in sorted(set(args.hours), reverse=True):
        while not ready(h * 60, a):
            if not args.wait:
                raise RuntimeError(f"Awaiting complete {h}h univariate reports")
            time.sleep(120)
        build(h * 60, a)


if __name__ == "__main__":
    main()
