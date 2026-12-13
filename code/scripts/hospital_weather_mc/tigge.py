"""Secondary ECMWF TIGGE panel for complete day-ahead test coverage.

.venv/bin/python -B code/scripts/hospital_weather_mc/tigge.py

Use control and ten perturbed members from monthly source extracts. The previously
merged TIGGE parquet lacks perturbed members after 2023. Keep the 51-member study's
timeline, 77 sites, ERA5 verification values and rolling minimum-CRPS EMOS procedure.
"""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ThreadPoolExecutor

import inputs as main
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.special import ndtr

DEST = main.DEST.parent / "tigge/inputs"
SOURCE = main.INTERIM.parent / "external/weather/tigge_ens"
DAY, RUNS, STEPS, PAD = main.DAY, main.RUNS, main.STEPS, main.PAD
MEMBERS = 11
TEST = DAY >= "2025-06-01"


def load():
    t0 = time.monotonic()
    pa.set_cpu_count(4)
    pa.set_io_thread_count(3)
    r = pd.read_csv(main.V2 / "roster.csv").sort_values("j")
    j = r.j.to_numpy()
    sites = pd.Index(r.site)
    assert sites.is_unique and np.array_equal(j, np.arange(77))
    raw = np.full((len(RUNS), len(j), len(STEPS), MEMBERS), np.nan, "float32")
    months = RUNS.strftime("%Y-%m")
    files = [
        (month, kind)
        for month in months.unique()
        for kind in ("control_forecast_sites", "perturbed_forecast_sites")
    ]

    def read_month(key):
        month, kind = key
        path = SOURCE / kind / f"{month}.parquet"
        runs = RUNS[months == month]
        table = pq.read_table(
            path,
            columns=["run_time", "valid_time", "site_code", "step_hours", "member", "t2m"],
            filters=[("site_code", "in", sites.tolist()), ("step_hours", "in", STEPS.tolist())],
            use_threads=False,
        )
        frame = table.to_pandas(use_threads=False)
        frame = frame[frame.run_time.isin(runs)]
        ix = RUNS.get_indexer(frame.run_time)
        m = frame.member.to_numpy()
        jj = sites.get_indexer(frame.site_code)
        step = frame.step_hours.to_numpy().astype(int)
        assert np.all(ix >= 0) and np.all(jj >= 0)
        expected = np.arange(1, 11) if kind.startswith("perturbed") else np.array([0])
        assert np.array_equal(np.unique(m), expected)
        assert np.array_equal(frame.valid_time.array.asi8 - RUNS.asi8[ix], step * 3_600_000_000_000)
        where = ix, jj, (step - 18) // 6, m
        assert np.unique(np.ravel_multi_index(where, raw.shape)).size == len(frame)
        assert len(frame) == len(runs) * len(j) * len(STEPS) * len(expected)
        raw[where] = frame.t2m.to_numpy() - 273.15

    with ThreadPoolExecutor(max_workers=7) as workers:
        list(workers.map(read_month, files))
    when = RUNS.asi8[:, None] + STEPS * 3_600_000_000_000
    chosen = ds.field("site_code").isin(sites) & pc.hour(ds.field("datetime")).isin([0, 6, 12, 18])
    era = (
        ds.dataset(main.INTERIM / "weather_reanalysis.parquet")
        .to_table(columns=["site_code", "datetime", "t2m"], filter=chosen)
        .to_pandas()
    )
    values = era.pivot(index="datetime", columns="site_code", values="t2m").reindex(
        index=pd.DatetimeIndex(when.ravel(), tz="UTC"), columns=sites
    )
    truth = (
        values.to_numpy().reshape(len(RUNS), len(STEPS), len(j)).transpose(0, 2, 1) - 273.15
    ).astype("float32")
    for x in (truth, raw):
        assert np.isfinite(x).all() and -70 < x.min() <= x.max() < 65
    fields = dict(day=DAY.to_numpy(), j=j, steps=STEPS, raw=raw[PAD:], truth=truth[PAD:])
    with np.load(main.DEST / "panel.npz") as reference:
        for column in ["day", "j", "steps", "truth"]:
            np.testing.assert_array_equal(reference[column], fields[column])
    print(
        "All 11 members and ERA5 present",
        raw.shape,
        round(time.monotonic() - t0, 1),
        "seconds",
        flush=True,
    )
    return fields, raw, truth


def fit(workers):
    fields, raw, truth = load()
    t0 = time.monotonic()
    data = np.stack((raw.mean(-1, dtype=float), raw.var(-1, ddof=1, dtype=float), truth))
    series, tasks, matches = {}, [], {}
    for j in range(len(fields["j"])):
        for k in range(len(STEPS)):
            x = np.ascontiguousarray(data[:, :, j, k])
            key = hashlib.sha256(x.tobytes()).digest()
            if key not in series:
                idx = len(tasks)
                series[key] = idx
                tasks.append((idx, x))
                matches[idx] = []
            idx = series[key]
            assert np.array_equal(x, tasks[idx][1])
            matches[idx].append((j, k))
    print("Fitting", len(tasks), "distinct site × step series", flush=True)
    stats = {}
    worst = 0.0
    mu = np.full(fields["truth"].shape, np.nan)
    sigma = np.full_like(mu, np.nan)
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for pos, (idx, out, record, norm) in enumerate(pool.imap_unordered(main.roll, tasks), 1):
            worst = max(worst, norm)
            for key, n in record.items():
                stats[key] = stats.get(key, 0) + len(matches[idx]) * n
            for j, k in matches[idx]:
                mu[:, j, k], sigma[:, j, k] = out.T
            if pos % 60 == 0:
                print(pos, "of", len(tasks), "series,", stats["fail"], "failures", flush=True)
    assert (
        stats["fail"] == 0
        and np.isfinite(mu).all()
        and np.isfinite(sigma).all()
        and np.all(sigma > 0)
    )
    checks = dict(
        ifs_source=str(SOURCE.relative_to(main.ROOT)),
        perturbed_members=list(range(1, 11)),
        control_member=0,
        sites=len(fields["j"]),
        target_dates=len(DAY),
        steps=STEPS.tolist(),
        members=MEMBERS,
        prehistory_days=PAD,
        window=main.WINDOW,
        issue_lag_days=main.LAG,
        minimum_valid_training_days=main.MIN_N,
        min_intercept_variance=main.MIN_VAR,
        first_history_run=str(RUNS[0]),
        last_history_run_for_first_target=str(RUNS[PAD - main.LAG]),
        first_target_run=str(RUNS[PAD]),
        last_target_run=str(RUNS[-1]),
        gradient_max_abs_error=main.gradient_check(),
        max_projected_gradient=float(worst),
        min_sigma=float(sigma.min()),
        max_sigma=float(sigma.max()),
        history_series=len(tasks),
        counts=stats,
    )
    DEST.mkdir(parents=True, exist_ok=True)
    temp = DEST / "panel.tmp.npz"
    np.savez(temp, **fields, mu=mu, sigma=sigma)
    temp.replace(DEST / "panel.npz")
    (DEST / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("Saved TIGGE panel", mu.shape, round(time.monotonic() - t0, 1), "seconds", flush=True)


def verify():
    """Audit the six UTC knots and 48 target half-hours against the v2 control."""
    with np.load(DEST / "panel.npz") as data:
        day = pd.DatetimeIndex(data["day"])
        raw, truth, mu, sigma = (data[key] for key in ["raw", "truth", "mu", "sigma"])
        assert np.array_equal(day, DAY) and np.array_equal(data["steps"], STEPS)
        assert (
            raw.shape == (1073, 77, 6, MEMBERS)
            and truth.shape == mu.shape == sigma.shape == raw.shape[:-1]
        )
        assert all(np.isfinite(z).all() for z in [raw, truth, mu, sigma]) and sigma.min() > 0
    with np.load(main.DEST / "panel.npz") as reference:
        common = np.isfinite(reference["mu"]).all((1, 2))
        np.testing.assert_array_equal(reference["truth"], truth)
    c = pd.read_parquet(main.V2 / "cases/d01.parquet")
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    j = c.j.to_numpy()
    d = day.get_indexer(c.day)
    t = c["first"].to_numpy()[:, None] + np.arange(48)
    run = RUNS.asi8[PAD:][d]
    np.testing.assert_array_equal(run, pd.DatetimeIndex(c.issue).normalize().asi8)
    with np.load(main.V2 / "panel.npz") as meter:
        delta = meter["utc"][t] - run[:, None]
        mask = np.isfinite(meter["y"][t, j[:, None]]) & ~c.clock_change.to_numpy()[:, None]
    six = 6 * 3_600_000_000_000
    left = delta // six - 3
    weight = (delta % six) / six
    right = left + (weight > 0)
    assert left.min() >= 0 and right.max() < len(STEPS)
    ctrl = raw[d, j, :, 0]
    lo, hi = (np.take_along_axis(ctrl, k, axis=1) for k in (left, right))
    control = (lo + weight * (hi - lo)).astype("float32")
    with np.load(main.V2 / "inputs/temperature_test_d01.npz") as f:
        assert np.array_equal(c.day, f["day"]) and np.array_equal(j, f["j"])
        np.testing.assert_array_equal(control, f["future"][:, -48:])
    valid_day = day.isin(c.day[mask.any(1)])
    report = dict(
        control_unchanged_half_hours=int(control.size),
        all_members_present=True,
        distinct_tigge_paths=len({raw[TEST, s].tobytes() for s in range(77)}),
        distinct_era5_paths=len({truth[TEST, s].tobytes() for s in range(77)}),
    )
    for label, keep in [
        ("all_test", TEST),
        ("scored_test", valid_day),
        ("shared_with_51", valid_day & common),
        ("recovered", valid_day & ~common),
    ]:
        subset = keep[d]
        vals = np.sort(raw[keep].astype(float), axis=-1)
        target = truth[keep]
        w = (2 * np.arange(1, MEMBERS + 1) - MEMBERS - 1) / MEMBERS**2
        empirical = np.mean(np.abs(vals - target[..., None]), axis=-1) - vals @ w
        z = (target - mu[keep]) / sigma[keep]
        normal = sigma[keep] * (
            z * (2 * ndtr(z) - 1) + 2 * main.I_TWO_PI * np.exp(-0.5 * z * z) - main.I_PI
        )
        report[label] = dict(
            dates=int(keep.sum()),
            sites=int(np.unique(j[subset & mask.any(1)]).size),
            site_days=int(mask[subset].any(1).sum()),
            half_hours=int(mask[subset].sum()),
            verification_knots=int(normal.size),
            raw_empirical_crps_c=float(empirical.mean()),
            emos_gaussian_crps_c=float(normal.mean()),
        )
    assert report["scored_test"]["dates"] == 340 and report["scored_test"]["half_hours"] == 1199016
    (DEST / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=15, choices=range(1, 16))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        fit(args.workers)
    verify()
