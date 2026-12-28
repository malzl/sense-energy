"""Reproduce the daily-issue benchmark with high-demand scores by service group.

Run on the local scoring host. Reads existing forecasts, never trains or uploads.
Keep BLAS, OpenMP and Numba at one thread per process.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from brief_scores import reliability
from cadence_scores import SITE, path_for, schema
from cpu_residuals import Replay
from dispatch import SPECS
from grid import HALF, PRIV, P, load
from numba import njit
from paper_benchmark import LABELS, ROOT
from paper_input_rows import with_fitted_models
from stream import RAM
from summarise import B, publish
from verify import exact

CACHE = PRIV / "benchmark_tail"
GROUPS = ["Acute", "Other inpatient", "Other clinical"]
METRICS = ("crps", "mae", "coverage80", "width80", "twcrps95", "event95")
DAYS = [f"day_{k}" for k in range(1, 8)] + ["week"]


@njit(cache=True)
def score(y, q, p, threshold, standard):
    out = np.zeros((77, 7, 7))
    lo, mid, hi = [np.searchsorted(p, v) for v in (0.1, 0.5, 0.9)]
    for j in range(len(y)):
        for t in range(336):
            if np.isfinite(y[j, t]):
                observed = y[j, t]
                x = q[j, t]
                crps, tail, _ = exact(x, p, observed, threshold[j])
                assert abs(crps - standard[j, t]) < 2e-6 * (1 + crps)
                assert 0 <= tail <= crps + 1e-6
                row = out[j, t // 48]
                row[0] += 1
                row[1] += crps
                row[2] += abs(x[mid] - observed)
                row[3] += int(x[lo] <= observed <= x[hi])
                row[4] += x[hi] - x[lo]
                row[5] += tail
                row[6] += int(observed > threshold[j])
    return out


def evaluate(key, smoke=False):
    a = load("main")
    tr, te, _, _, start, stop = a["split"]
    threshold = np.nanquantile(a["y"][tr:te], 0.95, axis=0) / a["scale"]
    path = CACHE / (key + ".npz")
    if path.exists() and not smoke:
        with np.load(path) as old:
            for field in ("anchors", "split", "scale", "service"):
                np.testing.assert_array_equal(old[field], a[field])
            np.testing.assert_array_equal(old["threshold"], threshold)
        return key
    cpu = key.startswith("cpu_")
    replay = Replay(key[4:]) if cpu else None
    if cpu:
        p = P
    else:
        rev, p = schema(SPECS[key][0])
    anchors = a["anchors"]
    assert len(anchors) == 399 and B == 3999
    blocks = (anchors - anchors[0]) // (48 * 14)
    totals = np.zeros((1 + blocks.max(), 77, 7, 7))
    for k, b in enumerate(anchors):
        if smoke and k not in (0, 100, 206, 398):
            continue
        if cpu:
            q = replay.forecast(b, [0])[0, :, :336]
        else:
            src = RAM / "native" / key / str(b) / "00.npz"
            with np.load(src) as f:
                assert f["origin"].item() == b and f["revision"].item() == rev
                np.testing.assert_array_equal(f["p"], p)
                q = (f["q"][:, :336] / a["scale"][:, None, None]).astype("f")
        assert q.shape == (77, 336, len(p)) and np.isfinite(q).all()
        assert (q[:, :, 1:] >= q[:, :, :-1]).all()
        idx = np.arange(b, b + 336)
        t = idx.clip(max=stop - 1)
        valid = (idx >= start) & (idx < stop) & (a["clock"][t] == a["clock"][b - 1])
        assert (a["utc"][t[valid]] == a["utc"][b] + (idx[valid] - b) * HALF).all()
        obs = np.where(valid[:, None] & a["ok"][b], a["y"][t], np.nan)
        obs /= a["scale"]
        with np.load(path_for(key, b, 0)) as f:
            assert f["origin"].item() == b
            np.testing.assert_array_equal(f["split"], a["split"])
            baseline = f["crps"]
        np.testing.assert_array_equal(np.isfinite(baseline), np.isfinite(obs.T))
        totals[blocks[k]] += score(obs.T, q, p, threshold, baseline)
    if not smoke:
        assert totals[..., 0].sum() == 9584082
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            totals=totals,
            threshold=threshold,
            **{v: a[v] for v in ("anchors", "scale", "split", "service")},
        )
        tmp.replace(path)
    print("checked", key, int(totals[..., 0].sum()), flush=True)
    return key


def report():
    a = load("main")
    groups = {"All": np.ones(77, bool), **{g: a["service"] == k for k, g in enumerate(GROUPS)}}
    assert [x.sum() for x in groups.values()] == [77, 11, 26, 40]
    table = pd.read_csv(ROOT / "24h" / "benchmark.csv").set_index(["method", "lead_window"])
    records = []
    draws = {}
    raw = {}
    for key in LABELS:
        with np.load(CACHE / (key + ".npz")) as f:
            x = f["totals"]
        x = np.concatenate([x, x.sum(axis=2, keepdims=True)], axis=2)
        assert np.all(x[..., 0].sum(axis=0) > 0)
        if not raw:
            counts = x[..., 0].copy()
            events = x[..., -1].copy()
            w = np.random.default_rng(20261221).exponential(size=(B, len(x)))
        np.testing.assert_array_equal(x[..., 0], counts)
        np.testing.assert_array_equal(x[..., -1], events)
        raw[key] = 100 * x[..., 1:].sum(axis=0) / counts.sum(axis=0)[..., None]
        draws[key] = {name: np.zeros((B, 8, len(METRICS))) for name in groups}
        for day, label in enumerate(DAYS):
            value = x[:, :, day, :]
            weighted = (w @ value.reshape(len(x), -1)).reshape(B, 77, -1)
            mean = 100 * weighted[:, :, 1:] / weighted[:, :, :1]
            for group, mask in groups.items():
                samples = mean[:, mask, :].mean(1)
                draws[key][group][:, day] = samples
                low, high = np.quantile(samples, [0.025, 0.975], axis=0)
                point = raw[key][mask, day].mean(0)
                n = int(value[:, mask, 0].sum())
                if group == "All":
                    row = table.loc[key, label]
                    assert row.forecasts == n
                    np.testing.assert_allclose(
                        point[:4],
                        row[["crps_pct", "mae_pct", "coverage80_pct", "width80_pct"]].astype(float),
                        atol=0.00002,
                    )
                rec = dict(
                    method=key,
                    label=LABELS[key],
                    service=group,
                    sites=mask.sum(),
                    lead_window=label,
                    forecasts=n,
                    refresh_hours=24,
                    period="test",
                    test_start="2025-04-01",
                    test_end="2026-05-08",
                    levels=21 if key == "c2" else 103,
                )
                for q, v in zip(
                    (25, 50, 75), np.percentile(raw[key][mask, day, 0], [25, 50, 75]), strict=True
                ):
                    rec[f"site_crps_p{q}_pct"] = v
                for k, metric in enumerate(METRICS):
                    rec[metric + "_pct"] = point[k]
                    rec[metric + "_lo95"] = low[k]
                    rec[metric + "_hi95"] = high[k]
                records.append(rec)
    diff = []
    for key in ("base", "c2", "cpu_uni", "cpu_ewma"):
        for group, mask in groups.items():
            samples = draws["large"][group] - draws[key][group]
            val = (raw["large"] - raw[key])[mask].mean(0)
            lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
            for i, label in enumerate(DAYS):
                for k, metric in enumerate(METRICS[:-1]):
                    diff.append(
                        dict(
                            model="large",
                            reference=key,
                            service=group,
                            lead_window=label,
                            metric=metric,
                            delta_pp=val[i, k],
                            lo95=lo[i, k],
                            hi95=hi[i, k],
                        )
                    )
    dest = ROOT / "24h"
    curves = []
    with np.load(SITE / "large_1440.npz") as file:
        counts = file["n"]
    assert counts.sum() == 9584082
    for key in LABELS:
        curve = reliability(key, 1440, counts)
        curves.append(
            curve.assign(
                refresh_hours=24, period="test", test_start="2025-04-01", test_end="2026-05-08"
            )
        )
    curves = pd.concat(curves, ignore_index=True)
    assert len(curves) == 948
    publish(curves, dest / "benchmark_reliability.csv")
    service = pd.DataFrame(records)
    publish(service, dest / "benchmark_by_service.csv")
    publish(with_fitted_models(service, 2), PRIV.parents[1] / "revision" / "supplementary_data_2.csv")
    publish(pd.DataFrame(diff), dest / "benchmark_differences.csv")
    print(
        "Confirmed all 80 original benchmark rows, including all 9,584,082 observations per method."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    CACHE.mkdir(exist_ok=True, mode=0o700)
    if not args.report_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(evaluate, LABELS, [args.smoke] * len(LABELS)))
    if not args.smoke:
        report()
