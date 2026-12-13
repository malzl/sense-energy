"""One-day ECMWF IFS ENS input trajectories with rolling EMOS calibration.

Run from repository root with .venv/bin/python -B code/scripts/hospital_weather_mc/inputs.py
Target dates are naive UK calendar labels. Each row uses the previous calendar date's
00 UTC run. Steps are hours from this run. ERA5 is used only for verification and lagged fits.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Configure workers before importing NumPy and SciPy.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[3]
INTERIM = ROOT / "code/data/interim"
V2 = ROOT / "results/experiments/hospital_forecast_v2"
DEST = ROOT / "results/experiments/hospital_weather_mc/inputs"
STEPS = np.arange(18, 49, 6)
WINDOW, LAG = 30, 7
PAD = WINDOW + LAG - 1
DAY = pd.date_range("2023-06-01", "2026-05-08", freq="D").as_unit("ns")
RUNS = pd.date_range(
    DAY[0] - np.timedelta64(PAD + 1, "D"), DAY[-1] - np.timedelta64(1, "D"), freq="D", tz="UTC"
).as_unit("ns")


def save(name, **fields):
    temp = DEST / (name + ".tmp.npz")
    np.savez(temp, **fields)
    temp.replace(DEST / (name + ".npz"))


def base():
    """Include 36 earlier run dates in memory, so the first fit can use the full window."""
    t0 = time.monotonic()
    DEST.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(4)
    pa.set_io_thread_count(3)
    r = pd.read_csv(V2 / "roster.csv").sort_values("j")
    j = r.j.to_numpy()
    sites = pd.Index(r.site)
    assert np.array_equal(j, np.arange(77)) and sites.is_unique
    assert np.all(RUNS[PAD:].tz_localize(None) + np.timedelta64(1, "D") == DAY)
    raw = np.full((len(RUNS), len(j), len(STEPS), 51), np.nan, "float32")
    # Use the per-run extracts. Several early runs were acquired after the
    # monthly interim parquet files were assembled and are absent from them.
    names = ["run_time", "valid_time", "site_code", "step_hours", "member", "grid", "t2m"]
    folder = INTERIM.parent / "external/weather/ifs_ens/sites"
    paths = [folder / f"{run:%Y%m%d}T00z.parquet" for run in RUNS]

    def read_run(task):
        ix, path = task
        if not path.exists():
            return None
        frame = pq.read_table(
            path,
            columns=names,
            use_threads=False,
            filters=[("site_code", "in", sites.tolist()), ("step_hours", "in", STEPS.tolist())],
        ).to_pandas(use_threads=False)
        site = sites.get_indexer(frame.site_code)
        step = frame.step_hours.to_numpy().astype(int)
        member = frame.member.to_numpy()
        if not len(frame):
            return None
        assert np.all(site >= 0) and member.min() >= 0 and member.max() <= 50
        assert frame.run_time.eq(RUNS[ix]).all() and frame.grid.eq(frame.grid.iloc[0]).all()
        assert np.array_equal(frame.valid_time.array.asi8 - RUNS.asi8[ix], step * 3_600_000_000_000)
        key = (site, (step - 18) // 6, member)
        assert np.unique(np.ravel_multi_index(key, raw.shape[1:])).size == len(frame)
        raw[ix][key] = frame.t2m.to_numpy() - 273.15
        return frame.grid.iloc[0]

    with ThreadPoolExecutor(max_workers=8) as workers:
        grids = pd.Series(list(workers.map(read_run, enumerate(paths))), index=RUNS)
    print(
        "IFS read",
        grids.value_counts().to_dict(),
        "runs",
        round(time.monotonic() - t0, 1),
        "seconds",
        flush=True,
    )
    when = RUNS.asi8[:, None] + STEPS * 3_600_000_000_000
    chosen = ds.field("site_code").isin(sites) & pc.hour(ds.field("datetime")).isin([0, 6, 12, 18])
    era = (
        ds.dataset(INTERIM / "weather_reanalysis.parquet")
        .to_table(columns=["site_code", "datetime", "t2m"], filter=chosen)
        .to_pandas()
    )
    values = era.pivot(index="datetime", columns="site_code", values="t2m").reindex(
        index=pd.DatetimeIndex(when.ravel(), tz="UTC"), columns=sites
    )
    truth = (
        values.to_numpy().reshape(len(RUNS), len(STEPS), len(j)).transpose(0, 2, 1) - 273.15
    ).astype("float32")
    for x in (raw, truth):
        x[~np.isfinite(x) | (x < -70) | (x > 65)] = np.nan
    fields = dict(day=DAY.to_numpy(), j=j, steps=STEPS, raw=raw[PAD:], truth=truth[PAD:])
    save("base", **fields)
    print(
        "Saved base.npz",
        fields["raw"].shape,
        "missing",
        np.isnan(fields["raw"]).sum(),
        np.isnan(fields["truth"]).sum(),
        "in",
        round(time.monotonic() - t0, 1),
        "seconds",
        flush=True,
    )
    evidence = dict(
        ifs_source=str(folder.relative_to(ROOT)),
        era5_source="code/data/interim/weather_reanalysis.parquet",
        first_run_by_grid={grid: str(q.index.min()) for grid, q in grids.groupby(grids)},
        last_run_by_grid={grid: str(q.index.max()) for grid, q in grids.groupby(grids)},
        runs_by_grid=grids.value_counts().to_dict(),
        missing_run_files=int(grids.isna().sum()),
    )
    (DEST / "sources.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return fields, raw, truth


# Same Gaussian EMOS family as weather/ensemble_calibration.py. Optimize the
# nonnegative variance coefficients directly. Squared parameters with warm starts
# can get stuck at a zero derivative whenever an earlier fit reaches zero.
MIN_N = 23  # at least 75% of 30
MIN_VAR = 1e-8
BOUNDS = [(None, None), (None, None), (MIN_VAR, None), (0.0, None)]
I_PI = 1 / np.sqrt(np.pi)
I_TWO_PI = 1 / np.sqrt(2 * np.pi)


def objective(theta, m, v, y):
    """Mean normal CRPS and analytic gradient for a+b*m, variance c+d*v."""
    a, b, c, d = theta
    sd = np.sqrt(c + d * v)
    z = (y - a - b * m) / sd
    q = 2 * ndtr(z) - 1
    s = 2 * I_TWO_PI * np.exp(-0.5 * z * z) - I_PI
    grad = 0.5 * s / sd
    return (sd @ (z * q + s)) / len(y), np.array([-q.sum(), -q @ m, grad.sum(), grad @ v]) / len(y)


def projected(result):
    g = result.jac.copy()
    if result.x[2] <= MIN_VAR + 1e-11:
        g[2] = min(0.0, g[2])
    if result.x[3] <= 1e-11:
        g[3] = min(0.0, g[3])
    return np.max(np.abs(g))


def roll(task):
    """Fit one unique site/step series. No observations after run r-7 enter its fit."""
    uid, data = task
    m, v, y = data
    valid = np.isfinite(m) & np.isfinite(v) & np.isfinite(y)
    output = np.full((len(DAY), 2), np.nan)
    stats = dict(missing_inputs=0, short_history=0, fail=0, retried=0, boundary=0)
    worst = 0.0
    for t, r in enumerate(range(PAD, len(m))):
        if not (np.isfinite(m[r]) and np.isfinite(v[r])):
            stats["missing_inputs"] += 1
            continue
        win = slice(r - LAG - WINDOW + 1, r - LAG + 1)
        good = valid[win]
        if good.sum() < MIN_N:
            stats["short_history"] += 1
            continue
        x, w, z = m[win][good], v[win][good], y[win][good]
        centre = x.mean()
        x0 = [z.mean(), 1.0, max((z - x).var(), 0.01), 1.0]
        args = (x - centre, w, z)

        def fit(start, tol, args=args):
            return minimize(
                objective,
                start,
                args=args,
                method="L-BFGS-B",
                jac=True,
                bounds=BOUNDS,
                options=dict(gtol=1e-6, ftol=tol, maxls=50),
            )

        res = fit(x0, 1e-10)
        if not res.success or not np.isfinite(res.fun) or projected(res) > 5e-4:
            stats["retried"] += 1
            alt = fit([z.mean(), 0.9, 0.1, 0.2], 1e-13)
            if (
                alt.success
                and np.isfinite(alt.fun)
                and (not res.success or not np.isfinite(res.fun) or alt.fun <= res.fun + 1e-8)
            ):
                res = alt
        if not res.success or not np.isfinite(res.fun) or projected(res) > 5e-4:
            stats["fail"] += 1
            continue
        a, b, c, d = res.x
        mu, sigma = a + b * (m[r] - centre), np.sqrt(c + d * v[r])
        if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0.0:
            stats["fail"] += 1
            continue
        output[t] = mu, sigma
        worst = max(worst, projected(res))
        stats["boundary"] += int(c <= MIN_VAR + 1e-11 or d <= 1e-11)
    return uid, output, stats, worst


def gradient_check():
    rng = np.random.default_rng(413)
    x = rng.normal(0.0, 4.0, WINDOW)
    v = rng.exponential(0.7, WINDOW)
    y = 5.0 + 0.85 * x + rng.standard_normal(WINDOW)
    p = np.array([4.3, 0.91, 0.5, 0.82])
    _, grad = objective(p, x, v, y)
    eps = 1e-5
    numeric = [
        (objective(p + delta, x, v, y)[0] - objective(p - delta, x, v, y)[0]) / (2 * eps)
        for delta in np.eye(4) * eps
    ]
    np.testing.assert_allclose(numeric, grad, rtol=1e-6, atol=1e-8)
    return float(np.max(np.abs(grad - numeric)))


def calibration(fields, raw, truth, workers):
    t0 = time.monotonic()
    checks = dict(
        gradient_max_abs_error=gradient_check(),
        window=WINDOW,
        issue_lag_days=LAG,
        minimum_valid_training_days=MIN_N,
        min_intercept_variance=MIN_VAR,
        first_target=str(DAY[0].date()),
        last_target=str(DAY[-1].date()),
        first_history_run=str(RUNS[0]),
        last_history_run_for_first_target=str(RUNS[PAD - LAG]),
        first_target_run=str(RUNS[PAD]),
        last_target_run=str(RUNS[-1]),
        sites=len(fields["j"]),
        target_dates=len(DAY),
        steps=STEPS.tolist(),
        members=51,
    )
    assert RUNS[PAD - LAG] - RUNS[0] == np.timedelta64(WINDOW - 1, "D")
    # Exact shared paths can reuse the same fit. Identical inputs are required,
    # including ERA5 verification values and missingness for every training date.
    data = np.stack((raw.mean(-1, dtype=float), raw.var(-1, ddof=1, dtype=float), truth))
    series = {}
    tasks = []
    matches = {}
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
            assert np.array_equal(x, tasks[idx][1], equal_nan=True)
            matches[idx].append((j, k))
    print("Distinct site-step histories", len(tasks), "fitting on", workers, "CPUs", flush=True)
    stats = {}
    worst = 0.0
    mu = np.full(fields["truth"].shape, np.nan)
    sigma = np.full_like(mu, np.nan)
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for i, (idx, out, record, norm) in enumerate(pool.imap_unordered(roll, tasks), 1):
            worst = max(worst, norm)
            for key, n in record.items():
                stats[key] = stats.get(key, 0) + len(matches[idx]) * n
            for j, k in matches[idx]:
                mu[:, j, k], sigma[:, j, k] = out.T
            if i % 30 == 0:
                print(
                    i,
                    "of",
                    len(tasks),
                    "series in",
                    round(time.monotonic() - t0, 1),
                    "s. Failures",
                    stats["fail"],
                    flush=True,
                )
    assert np.array_equal(np.isfinite(mu), np.isfinite(sigma))
    ok = np.isfinite(sigma)
    assert np.all(sigma[ok] > 0) and ok.any()
    assert stats["missing_inputs"] + stats["short_history"] + stats["fail"] == (~ok).sum()
    checks.update(
        history_series=len(tasks),
        counts=stats,
        max_projected_gradient=float(worst),
        min_sigma=float(sigma[ok].min()),
        max_sigma=float(sigma[ok].max()),
    )
    save("panel", **fields, mu=mu, sigma=sigma)
    print(
        "Saved panel.npz",
        ok.sum(),
        "valid forecasts in",
        round(time.monotonic() - t0, 1),
        "s.",
        stats,
        flush=True,
    )
    for name, mask in [("all", np.ones(len(DAY), bool)), ("test", DAY >= "2025-06-01")]:
        raw0, truth0, mu0, sd0 = fields["raw"][mask], fields["truth"][mask], mu[mask], sigma[mask]
        good = np.isfinite(mu0) & np.isfinite(sd0) & np.isfinite(truth0) & np.isfinite(raw0).all(-1)
        m = np.sort(raw0[good].astype(float), axis=-1)
        w = (2 * np.arange(1, 52) - 52) / 51**2
        y = truth0[good]
        raw_crps = np.mean(np.abs(m - y[:, None]), axis=-1) - m @ w
        z = (y - mu0[good]) / sd0[good]
        normal_crps = sd0[good] * (
            z * (2 * ndtr(z) - 1) + 2 * I_TWO_PI * np.exp(-0.5 * z * z) - I_PI
        )
        checks[name] = dict(
            raw_shape=list(raw0.shape),
            missing_members=int(np.isnan(raw0).sum()),
            missing_truth=int(np.isnan(truth0).sum()),
            missing_emos=int(np.isnan(mu0).sum()),
            joint_verification_knots=int(good.sum()),
            raw_empirical_crps_c=float(raw_crps.mean()),
            emos_gaussian_crps_c=float(normal_crps.mean()),
        )
    (DEST / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks, flush=True)


def coverage():
    """Verify eligible paths and count retained v2 observations in the original groups."""
    with np.load(DEST / "panel.npz") as data, np.load(DEST / "base.npz") as base_data:
        for name in base_data.files:
            np.testing.assert_array_equal(data[name], base_data[name])
        assert np.array_equal(data["day"], DAY) and np.array_equal(data["steps"], STEPS)
        raw, y, mu, sigma = (data[key] for key in ["raw", "truth", "mu", "sigma"])
    assert np.array_equal(np.isfinite(mu), np.isfinite(sigma))
    enough = np.isfinite(raw).all(-1)
    counts = np.cumsum(enough & np.isfinite(y), axis=0)
    history = counts[WINDOW - 1 : -LAG] - np.concatenate(
        [np.zeros((1, 77, 6)), counts[: -PAD - 1]], axis=0
    )
    # Independently confirm warm-up and missing-data rules on all dates whose
    # full history is in the saved panel, using cumulative counts.
    np.testing.assert_array_equal(np.isfinite(mu[PAD:]), enough[PAD:] & (history >= MIN_N))
    good = np.isfinite(mu).all((1, 2))
    complete = enough.all((1, 2))
    test = DAY >= "2025-06-01"
    records = dict(
        complete_raw_dates=int(complete[test].sum()),
        complete_emos_dates=int(good[test].sum()),
        test_missing_member_dates=DAY[test & ~complete].strftime("%Y-%m-%d").tolist(),
        test_short_history_dates=DAY[test & complete & ~good].strftime("%Y-%m-%d").tolist(),
        distinct_ifs_paths=len({raw[test, j].tobytes() for j in range(77)}),
        distinct_era5_paths=len({y[test, j].tobytes() for j in range(77)}),
    )
    c = pd.read_parquet(V2 / "cases/d01.parquet")
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    j = c.j.to_numpy()
    t = c["first"].to_numpy()[:, None] + np.arange(48)
    with np.load(V2 / "panel.npz") as a:
        scoring = np.isfinite(a["y"][t, j[:, None]]) & ~c.clock_change.to_numpy()[:, None]
        dates = pd.DatetimeIndex(a["day"][::48])
        ref = (
            (dates >= "2023-06-01") & (dates < "2025-06-01") & ~a["clock_change"][::48].astype(bool)
        )
    with np.load(V2 / "inputs/temperature_test_d01.npz") as a:
        assert np.array_equal(c.day, a["day"]) and np.array_equal(j, a["j"])
        issued = a["past"].reshape(-1, 48, 77).mean(1, dtype=float)
    assert ref.sum() == 727
    lo, hi = np.quantile(issued[ref], [0.1, 0.9], axis=0)
    temp = issued[c["first"].to_numpy() // 48, j]
    cold, hot = temp < lo[j], temp > hi[j]
    ix = DAY.get_indexer(c.day)
    assert np.all(ix >= 0)
    # These pre-existing categories describe support only. No classification
    # enters the EMOS estimation procedure.
    for label, subset in [
        ("all", np.ones(len(c), bool)),
        ("cold", cold),
        ("middle", ~(cold | hot)),
        ("hot", hot),
    ]:
        merged = subset & good[ix] & scoring.any(1)
        records[label] = dict(
            v2_slots=int(scoring[subset].sum()),
            matched_slots=int(scoring[merged].sum()),
            matched_days=int(c.day[merged].nunique()),
            matched_site_days=int(merged.sum()),
            matched_sites=int(c.j[merged].nunique()),
        )
    (DEST / "coverage.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=15, choices=range(1, 16))
    parser.add_argument(
        "--verify-only", action="store_true", help="Repeat coverage audit of saved arrays"
    )
    args = parser.parse_args()
    if not args.verify_only:
        fields, raw, truth = base()
        calibration(fields, raw, truth, args.workers)
    coverage()
