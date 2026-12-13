"""Calibrate the ECMWF ensemble temperature at hospital sites (EMOS) and keep member paths (ECC).

A demand forecast issued at 16:30 UK time can use the 00 UTC ECMWF ensemble run of the same day
(51 members: one control and 50 perturbed). Steps 24 to 48 h of that run cover the day-ahead
target day. For each site and step, EMOS (non-homogeneous Gaussian regression; Gneiting et al.
2005) turns the ensemble mean and variance into a normal distribution, fitted by minimum CRPS on a
rolling window of earlier runs. ECC-Q (Schefzik, Thorarinsdottir and Gneiting 2013) puts 51
equally spaced quantiles of that distribution back in the rank order of the raw members at each
step, so each calibrated member keeps the path in time of its raw member.

Truth is ERA5 2-m temperature at each site, which covers the whole test period. The NOAA ISD
station archive on disk ends on 24 August 2025; stations within 20 km check the result for
June to August 2025. A training run enters a window only when all its target steps are valid
before the issue (``LAG`` days); ``--lag 6`` repeats the test with the ERA5 release delay.

Stages
  fit   choose the window on the validation dates, then forecast and score the test dates
  days  score the weather tree against the calendar tree on colder, warmer, cold and hot
        forecast days, with one bootstrap over all 14-day date blocks of the test

Run with the project interpreter from the repository root:
  .venv/bin/python code/scripts/weather/ensemble_calibration.py fit
  .venv/bin/python code/scripts/weather/ensemble_calibration.py days
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

from sense_energy.config import DATA_DIR, PROJECT_ROOT

OUT = PROJECT_ROOT / "results/experiments/weather_calibration"
ROSTER = PROJECT_ROOT / "results/experiments/hospital_forecast/main/roster.csv"
ENSEMBLE = DATA_DIR / "interim/forecast_ifs_ens"
ERA5 = DATA_DIR / "interim/weather_reanalysis.parquet"
STATIONS = DATA_DIR / "interim/isd_hourly.parquet"
STATION_SITES = DATA_DIR / "interim/isd_site_stations.parquet"
#: The TIGGE control forecast that the weather tree used (00 UTC run, steps 0-72 h).
CONTROL = DATA_DIR / "interim/forecast_tigge_ens.parquet"

ALL_STEPS = (0, 6, 12, 18, 24, 30, 36, 42, 48)
#: Steps of the issue day's 00 UTC run that cover the day-ahead target day.
STEPS = (24, 30, 36, 42, 48)
MEMBERS = 51
VALIDATION = ("2025-04-01", "2025-05-30")
TEST = ("2025-06-01", "2026-05-08")
#: The year before the test, for the station check in every season.
PRETEST_YEAR = ("2024-06-01", "2025-05-30")
WINDOWS = (20, 30, 40, 60)
#: The latest training run is LAG days before the issue run: its step 48 is valid at 00 UTC on
#: the issue day, before the 16:30 issue.
LAG = 2
MIN_SHARE = 0.75
STATION_KM = 20.0
SEED = 413
DRAWS = 3999
BLOCK_DAYS = 14


# ---------------------------------------------------------------------------------------------
# Scores and the two post-processing steps (pure functions, tested)
# ---------------------------------------------------------------------------------------------


def gaussian_crps(mu, sigma, y):
    """CRPS of N(mu, sigma**2) for observation y (closed form)."""
    z = (np.asarray(y) - mu) / sigma
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return sigma * (z * (2 * ndtr(z) - 1) + 2 * pdf - 1 / np.sqrt(np.pi))


def ensemble_crps(members, y):
    """CRPS of the empirical distribution of the members (last axis): E|X - y| - E|X - X'| / 2."""
    x = np.sort(np.asarray(members, dtype=float), axis=-1)
    m = x.shape[-1]
    weights = (2 * np.arange(1, m + 1) - m - 1) / m**2
    return np.abs(x - np.asarray(y, dtype=float)[..., None]).mean(-1) - (x * weights).sum(-1)


def emos_objective(theta, m, v, y):
    """Mean Gaussian CRPS and its gradient for mu = a + b m and sigma**2 = c**2 + d**2 v."""
    a, b, c, d = theta
    mu = a + b * m
    sigma = np.sqrt(c * c + d * d * v)
    z = (y - mu) / sigma
    cdf = ndtr(z)
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    crps = sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / np.sqrt(np.pi))
    d_mu = -(2 * cdf - 1)
    d_sigma = 2 * pdf - 1 / np.sqrt(np.pi)
    grad = np.array(
        [
            d_mu.sum(),
            (d_mu * m).sum(),
            (d_sigma * c / sigma).sum(),
            (d_sigma * d * v / sigma).sum(),
        ]
    )
    return crps.mean(), grad / len(y)


def fit_emos(m, v, y, start=None):
    """Minimum-CRPS EMOS on one training window. The ensemble mean is centred on its window mean,
    so the intercept is close to the mean observation and the fit is well conditioned."""
    m, v, y = (np.asarray(x, dtype=float) for x in (m, v, y))
    centre = m.mean()
    if start is None:
        start = np.array([y.mean(), 1.0, max((y - m).std(), 0.1), 1.0])
    result = minimize(emos_objective, start, args=(m - centre, v, y), jac=True, method="L-BFGS-B")
    return result.x, centre


def emos_predict(theta, centre, m, v):
    a, b, c, d = theta
    return a + b * (np.asarray(m) - centre), np.sqrt(c * c + d * d * np.asarray(v))


def member_ranks(raw, rng):
    """Rank (0 .. M-1) of every member at each step (last axis), ties broken at random."""
    jitter = rng.random(raw.shape)
    order = np.lexsort((jitter, raw), axis=-1)
    return np.argsort(order, axis=-1)


def ecc(raw, mu, sigma, rng):
    """ECC-Q: the member with rank r at a step gets the quantile at level (r + 1) / (M + 1) of
    N(mu, sigma**2). raw has members on the last axis; mu and sigma have the other axes."""
    m = raw.shape[-1]
    levels = np.arange(1, m + 1) / (m + 1)
    quantiles = np.asarray(mu)[..., None] + np.asarray(sigma)[..., None] * ndtri(levels)
    return np.take_along_axis(quantiles, member_ranks(raw, rng), axis=-1)


def observation_rank(members, y, rng):
    """Rank of the observation among the members (0 .. M), ties broken at random."""
    members = np.asarray(members)
    y = np.asarray(y)[..., None]
    below = (members < y).sum(-1)
    ties = (members == y).sum(-1)
    return below + rng.integers(0, ties + 1)


def central_cover(members, y, level=0.8):
    """Does the central interval of the members (linear quantiles) contain y?"""
    lo, hi = np.quantile(members, [(1 - level) / 2, (1 + level) / 2], axis=-1)
    return (lo <= y) & (y <= hi)


def block_mean(values, site, day, start, draws=DRAWS, seed=SEED, block_days=BLOCK_DAYS):
    """Equal-site mean and its 95% interval: 14-day date blocks resampled jointly across sites."""
    values = np.asarray(values, dtype=float)
    site = np.asarray(site)
    days = (pd.DatetimeIndex(day) - pd.Timestamp(start)).days.to_numpy()
    # Resample only blocks that hold data (a season occupies some blocks of a year).
    block, labels = pd.factorize(days // block_days, sort=True)
    nb = len(labels)
    ns = site.max() + 1
    cell = block * ns + site
    total = np.bincount(cell, values, nb * ns).reshape(nb, ns)
    count = np.bincount(cell, None, nb * ns).reshape(nb, ns).astype(float)
    active = count.sum(0) > 0
    estimate = (total.sum(0)[active] / count.sum(0)[active]).mean()
    weights = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=draws)
    with np.errstate(invalid="ignore", divide="ignore"):
        sampled = np.nanmean(((weights @ total) / (weights @ count))[:, active], axis=1)
    lo, hi = np.nanquantile(sampled, [0.025, 0.975])
    return estimate, lo, hi, int(nb)


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


def panel_sites():
    return pd.Index(sorted(pd.read_csv(ROSTER).site))


def issue_runs(first_target, last_target):
    """00 UTC runs of the issue days (the day before each target day)."""
    one = pd.Timedelta(days=1)
    return pd.date_range(
        pd.Timestamp(first_target, tz="UTC") - one, pd.Timestamp(last_target, tz="UTC") - one
    )


def load_ensemble(sites, first_run, last_run, steps=ALL_STEPS):
    """2-m temperature (deg C) of the 00 UTC runs: (runs, sites, steps, members), NaN if missing."""
    stamp = pa.timestamp("ms", tz="UTC")
    selected = (
        (pc.hour(ds.field("run_time")) == 0)
        & ds.field("site_code").isin(list(sites))
        & ds.field("step_hours").isin(list(steps))
        & (ds.field("run_time") >= pa.scalar(first_run, type=stamp))
        & (ds.field("run_time") <= pa.scalar(last_run, type=stamp))
    )
    frame = (
        ds.dataset(ENSEMBLE, format="parquet")
        .to_table(columns=["site_code", "run_time", "step_hours", "member", "t2m"], filter=selected)
        .to_pandas()
    )
    if frame.duplicated(["site_code", "run_time", "step_hours", "member"]).any():
        raise ValueError("Duplicate ensemble values")
    runs = pd.date_range(first_run, last_run, freq="D")
    cube = np.full((len(runs), len(sites), len(steps), MEMBERS), np.nan, dtype="float32")
    cube[
        runs.get_indexer(pd.DatetimeIndex(frame.run_time).as_unit("ns")),
        sites.get_indexer(frame.site_code),
        pd.Index(steps).get_indexer(frame.step_hours.astype(int)),
        frame.member.to_numpy(int),
    ] = frame.t2m.to_numpy() - 273.15
    return runs, cube


def load_era5(sites, first, last):
    """ERA5 2-m temperature (deg C) at 00, 06, 12 and 18 UTC: DataFrame (times x sites)."""
    stamp = pa.timestamp("ns", tz="UTC")
    selected = (
        ds.field("site_code").isin(list(sites))
        & (ds.field("datetime") >= pa.scalar(first, type=stamp))
        & (ds.field("datetime") <= pa.scalar(last, type=stamp))
        & pc.hour(ds.field("datetime")).isin([0, 6, 12, 18])
    )
    frame = (
        ds.dataset(ERA5)
        .to_table(columns=["site_code", "datetime", "t2m"], filter=selected)
        .to_pandas()
    )
    return (
        frame.pivot(index="datetime", columns="site_code", values="t2m").reindex(columns=sites)
        - 273.15
    )


def load_stations(sites):
    """Hourly temperature (deg C) at the nearest NOAA ISD station of each site within 20 km."""
    pairs = pd.read_parquet(STATION_SITES).query("rank == 0").set_index("site_code").reindex(sites)
    pairs = pairs[pairs.distance_km <= STATION_KM]
    frame = (
        ds.dataset(STATIONS)
        .to_table(
            columns=["station_id", "datetime", "t_c"],
            filter=ds.field("station_id").isin(list(pairs.station_id.unique())),
        )
        .to_pandas()
        .pivot(index="datetime", columns="station_id", values="t_c")
    )
    return frame.reindex(columns=pairs.station_id).set_axis(pairs.index, axis=1), pairs


def load_control(sites, first_run, last_run):
    """TIGGE 00 UTC control 2-m temperature (deg C): (runs, sites, 13 steps 0-72 h)."""
    stamp = pa.timestamp("ms", tz="UTC")
    selected = (
        (ds.field("member") == 0)
        & (pc.hour(ds.field("run_time")) == 0)
        & ds.field("site_code").isin(list(sites))
        & (ds.field("run_time") >= pa.scalar(first_run, type=stamp))
        & (ds.field("run_time") <= pa.scalar(last_run, type=stamp))
    )
    frame = (
        ds.dataset(CONTROL)
        .to_table(columns=["site_code", "run_time", "step_hours", "t2m"], filter=selected)
        .to_pandas()
    )
    runs = pd.date_range(first_run, last_run, freq="D")
    cube = np.full((len(runs), len(sites), 13), np.nan)
    cube[
        runs.get_indexer(pd.DatetimeIndex(frame.run_time).as_unit("ns")),
        sites.get_indexer(frame.site_code),
        frame.step_hours.to_numpy(int) // 6,
    ] = frame.t2m.to_numpy() - 273.15
    return cube


def at_steps(table, runs, steps):
    """Values of a (times x sites) table at run + step: (runs, sites, steps)."""
    times = runs.as_unit("ns").asi8[:, None] + np.array(steps) * 3_600_000_000_000
    index = pd.DatetimeIndex(table.index).as_unit("ns").asi8
    position = np.searchsorted(index, times)
    found = (position < len(index)) & (index[np.minimum(position, len(index) - 1)] == times)
    values = table.to_numpy(dtype=float)[np.minimum(position, len(index) - 1)]
    values[~found] = np.nan
    return np.moveaxis(values, 2, 1)


# ---------------------------------------------------------------------------------------------
# Rolling EMOS
# ---------------------------------------------------------------------------------------------


def _fit_site(task):
    """Rolling EMOS for one site, every issue run and step: returns (issues, steps, 2) mu, sigma
    and (issues, steps, 4) parameters."""
    mean, var, truth, issues, window, lag = task
    mu_sigma = np.full((len(issues), mean.shape[1], 2), np.nan)
    params = np.full((len(issues), mean.shape[1], 4), np.nan)
    for k in range(mean.shape[1]):
        start = None
        for t, r in enumerate(issues):
            lo, hi = r - lag - window + 1, r - lag + 1
            if lo < 0 or not (np.isfinite(mean[r, k]) and np.isfinite(var[r, k])):
                continue
            m, v, y = mean[lo:hi, k], var[lo:hi, k], truth[lo:hi, k]
            ok = np.isfinite(m) & np.isfinite(v) & np.isfinite(y)
            if ok.sum() < MIN_SHARE * window:
                continue
            theta, centre = fit_emos(m[ok], v[ok], y[ok], start)
            start = theta
            params[t, k] = theta
            mu_sigma[t, k] = emos_predict(theta, centre, mean[r, k], var[r, k])
    return mu_sigma, params


def rolling_emos(mean, var, truth, issues, window, lag, workers):
    """EMOS forecasts for (issues, sites, steps); mean, var, truth are (runs, sites, steps)."""
    tasks = [
        (mean[:, j], var[:, j], truth[:, j], issues, window, lag) for j in range(mean.shape[1])
    ]
    with Pool(workers) as pool:
        results = pool.map(_fit_site, tasks)
    mu_sigma = np.stack([r[0] for r in results], axis=1)
    params = np.stack([r[1] for r in results], axis=1)
    return mu_sigma[..., 0], mu_sigma[..., 1], params


# ---------------------------------------------------------------------------------------------
# Stage: fit
# ---------------------------------------------------------------------------------------------


def score_cases(raw, mu, sigma, truth, runs, sites, rng):
    """Long table of scores for each (issue run, site, step) with complete members and truth."""
    calibrated = ecc(raw, mu, sigma, rng)
    complete = np.isfinite(raw).all(-1) & np.isfinite(truth) & np.isfinite(mu) & np.isfinite(sigma)
    r, j, k = np.where(complete)
    members, cal, y = raw[r, j, k].astype(float), calibrated[r, j, k], truth[r, j, k]
    mean = members.mean(-1)
    return pd.DataFrame(
        {
            "run": runs[r],
            "target_day": (runs[r] + pd.Timedelta(days=1)).tz_localize(None),
            "site": sites[j],
            "j": j,
            "step": np.array(STEPS)[k],
            "y": y,
            "raw_mean": mean,
            "raw_sd": members.std(-1, ddof=1),
            "mu": mu[r, j, k],
            "sigma": sigma[r, j, k],
            "crps_raw": ensemble_crps(members, y),
            "crps_ecc": ensemble_crps(cal, y),
            "crps_emos": gaussian_crps(mu[r, j, k], sigma[r, j, k], y),
            "cover_raw": central_cover(members, y),
            "cover_ecc": central_cover(cal, y),
            "cover_emos": np.abs(y - mu[r, j, k]) <= ndtri(0.9) * sigma[r, j, k],
            "rank_raw": observation_rank(members, y, rng),
            "rank_ecc": observation_rank(cal, y, rng),
        }
    )


def summarise(cases):
    rows = []
    for step, group in [("all", cases), *cases.groupby("step")]:
        by_site = group.groupby("j")
        for method, centre, spread in [
            ("raw", "raw_mean", "raw_sd"),
            ("ecc", "mu", "sigma"),
            ("emos", "mu", "sigma"),
        ]:
            error = group.y - group[centre]
            rows.append(
                {
                    "step": step,
                    "method": method,
                    "crps_c": by_site[f"crps_{method}"].mean().mean(),
                    "bias_c": error.groupby(group.j).mean().mean(),
                    "mae_c": error.abs().groupby(group.j).mean().mean(),
                    "rmse_c": np.sqrt((error**2).groupby(group.j).mean()).mean(),
                    "spread_c": group[spread].groupby(group.j).mean().mean(),
                    "coverage80": 100 * by_site[f"cover_{method}"].mean().mean(),
                    "cases": len(group),
                    "sites": group.j.nunique(),
                    "target_days": group.target_day.nunique(),
                }
            )
    return pd.DataFrame(rows)


def paired_rows(cases, label, start, pairs=(("ecc", "raw"), ("emos", "raw"), ("ecc", "emos"))):
    rows = []
    for step, group in [("all", cases), *cases.groupby("step")]:
        daily = group.groupby(["j", "target_day"])
        for method, reference in pairs:
            diff = daily[f"crps_{method}"].mean() - daily[f"crps_{reference}"].mean()
            index = diff.index.to_frame(index=False)
            estimate, lo, hi, blocks = block_mean(diff.to_numpy(), index.j, index.target_day, start)
            rows.append(
                {
                    "truth": label,
                    "step": step,
                    "method": method,
                    "reference": reference,
                    "change_crps_c": estimate,
                    "lo": lo,
                    "hi": hi,
                    "blocks": blocks,
                    "site_days": len(diff),
                    "sites": index.j.nunique(),
                }
            )
    return rows


def season(day):
    month = pd.DatetimeIndex(day).month
    return np.select(
        [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])],
        ["winter", "spring", "summer"],
        "autumn",
    )


def reference_check(label, issues, index, raw, mean, var, references, window, workers):
    """Raw ensemble and EMOS fitted to each reference, all scored against each reference.

    references: name -> (runs, sites, steps) truth. Gaussian EMOS for both fits; the raw
    ensemble uses its 51 members."""
    fits = {
        name: rolling_emos(mean, var, truth, index, window, LAG, workers)[:2]
        for name, truth in references.items()
    }
    frames = []
    for truth_name, truth in references.items():
        y_all = truth[index]
        ok = np.isfinite(y_all) & np.isfinite(raw[index]).all(-1)
        for mu, _ in fits.values():
            ok &= np.isfinite(mu)
        r, j, k = np.where(ok)
        members, y = raw[index][r, j, k].astype(float), y_all[r, j, k]
        frame = pd.DataFrame(
            {
                "period": label,
                "truth": truth_name,
                "target_day": (issues[r] + pd.Timedelta(days=1)).tz_localize(None),
                "j": j,
                "step": np.array(STEPS)[k],
                "crps_raw": ensemble_crps(members, y),
                "bias_raw": y - members.mean(-1),
                "cover_raw": central_cover(members, y),
            }
        )
        for fit_name, (mu, sigma) in fits.items():
            m, sd = mu[r, j, k], sigma[r, j, k]
            frame[f"crps_emos_{fit_name}"] = gaussian_crps(m, sd, y)
            frame[f"bias_emos_{fit_name}"] = y - m
            frame[f"cover_emos_{fit_name}"] = np.abs(y - m) <= ndtri(0.9) * sd
        frame["season"] = season(frame.target_day)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def check_summary(check):
    rows = []
    methods = ["raw", *[c.removeprefix("crps_") for c in check if c.startswith("crps_emos_")]]
    for (period, truth), group in check.groupby(["period", "truth"], sort=False):
        start = group.target_day.min()
        for part, sub in [("all", group), *sub_seasons(group)]:
            daily = sub.groupby(["j", "target_day"])
            for method in methods:
                row = {
                    "period": period,
                    "truth": truth,
                    "season": part,
                    "method": method,
                    "crps_c": sub.groupby("j")[f"crps_{method}"].mean().mean(),
                    "bias_c": sub.groupby("j")[f"bias_{method}"].mean().mean(),
                    "coverage80": 100 * sub.groupby("j")[f"cover_{method}"].mean().mean(),
                    "cases": len(sub),
                    "sites": sub.j.nunique(),
                    "first_target_day": str(sub.target_day.min().date()),
                    "last_target_day": str(sub.target_day.max().date()),
                }
                if method != "raw":
                    diff = daily[f"crps_{method}"].mean() - daily["crps_raw"].mean()
                    index = diff.index.to_frame(index=False)
                    est, lo, hi, nb = block_mean(diff.to_numpy(), index.j, index.target_day, start)
                    row.update(change_vs_raw_c=est, lo=lo, hi=hi, blocks=nb)
                rows.append(row)
    return pd.DataFrame(rows)


def sub_seasons(group):
    return [
        (name, group[group.season.eq(name)])
        for name in ("winter", "spring", "summer", "autumn")
        if group.season.eq(name).any()
    ]


def fit_stage(args):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    sites = panel_sites()
    validation, test = issue_runs(*VALIDATION), issue_runs(*TEST)
    year = issue_runs(*PRETEST_YEAR)
    first_run = year[0] - pd.Timedelta(days=max(WINDOWS) + max(LAG, args.lag) + 2)
    runs, cube = load_ensemble(sites, first_run, test[-1])
    print(f"ensemble {cube.shape} in {time.time() - t0:.0f} s", flush=True)
    target_cube = cube[:, :, [ALL_STEPS.index(s) for s in STEPS]]
    complete = np.isfinite(target_cube).all(-1)
    mean = np.where(complete, target_cube.mean(-1), np.nan).astype(float)
    var = np.where(complete, target_cube.var(-1, ddof=1), np.nan).astype(float)
    era5 = load_era5(sites, runs[0], test[-1] + pd.Timedelta(hours=48))
    truth_all = at_steps(era5, runs, ALL_STEPS)
    truth = truth_all[:, :, [ALL_STEPS.index(s) for s in STEPS]]
    print(f"truth {truth.shape}, missing {np.isnan(truth).mean():.4f}", flush=True)

    # Window length: the lowest mean Gaussian CRPS on the validation issue runs.
    val_index = runs.get_indexer(validation)
    selection = []
    for window in WINDOWS:
        mu, sigma, _ = rolling_emos(mean, var, truth, val_index, window, LAG, args.workers)
        cases = score_cases(
            target_cube[val_index],
            mu,
            sigma,
            truth[val_index],
            validation,
            sites,
            np.random.default_rng(SEED),
        )
        selection.append(
            {
                "window_runs": window,
                "crps_emos_c": cases.groupby("j").crps_emos.mean().mean(),
                "crps_raw_c": cases.groupby("j").crps_raw.mean().mean(),
                "cases": len(cases),
            }
        )
        print(selection[-1], f"{time.time() - t0:.0f} s", flush=True)
    selection = pd.DataFrame(selection)
    window = int(selection.loc[selection.crps_emos_c.idxmin(), "window_runs"])
    selection["chosen"] = selection.window_runs.eq(window)
    selection.to_csv(OUT / "window_selection.csv", index=False)

    test_index = runs.get_indexer(test)
    results = {}
    for lag in sorted({LAG, args.lag}):
        mu, sigma, params = rolling_emos(mean, var, truth, test_index, window, lag, args.workers)
        cases = score_cases(
            target_cube[test_index],
            mu,
            sigma,
            truth[test_index],
            test,
            sites,
            np.random.default_rng(SEED),
        )
        results[lag] = (mu, sigma, params, cases)
        print(f"test lag {lag}: {len(cases)} cases, {time.time() - t0:.0f} s", flush=True)
    mu, sigma, params, cases = results[LAG]
    cases.to_parquet(OUT / "test_cases.parquet", index=False)
    scores = summarise(cases).assign(lag_days=LAG)
    for lag, (_, _, _, other) in results.items():
        if lag != LAG:
            scores = pd.concat([scores, summarise(other).assign(lag_days=lag)])
    scores.to_csv(OUT / "scores.csv", index=False)

    start = pd.Timestamp(TEST[0])
    paired = paired_rows(cases, "era5", start)
    for lag, (_, _, _, other) in results.items():
        if lag != LAG:
            paired += [dict(r, truth=f"era5_lag{lag}") for r in paired_rows(other, "era5", start)]

    # Reference checks: EMOS fitted to ERA5 and to the nearest station within 20 km, both scored
    # against both. The station archive ends on 24 August 2025, so the test check covers June to
    # August 2025; the pre-test year (June 2024 to May 2025) covers all seasons.
    stations, pairs = load_stations(sites)
    station_truth = at_steps(stations.reindex(columns=sites), runs, STEPS)
    references = {"era5": truth, "station": station_truth}
    calibrated = ecc(target_cube[test_index], mu, sigma, np.random.default_rng(SEED))
    last_station = pd.Timestamp(stations.dropna(how="all").index.max()).tz_convert("UTC")
    summer = test[test + pd.Timedelta(hours=48) <= last_station]
    check = pd.concat(
        [
            reference_check(
                "test_jun_aug_2025",
                summer,
                runs.get_indexer(summer),
                target_cube,
                mean,
                var,
                references,
                window,
                args.workers,
            ),
            reference_check(
                "pretest_year",
                year,
                runs.get_indexer(year),
                target_cube,
                mean,
                var,
                references,
                window,
                args.workers,
            ),
        ],
        ignore_index=True,
    )
    check_table = check_summary(check)
    check_table.to_csv(OUT / "reference_check.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired.csv", index=False)
    used = sites[np.unique(check.query("truth == 'station'").j)]
    station_summary = {
        "sites": int(len(used)),
        "stations": int(pairs.loc[used, "station_id"].nunique()),
        "median_distance_km": float(pairs.loc[used, "distance_km"].median()),
        "last_station_reading": str(last_station),
    }
    print(f"reference checks {time.time() - t0:.0f} s", flush=True)

    # Rank histograms (all steps and by step).
    hist = []
    for step, group in [("all", cases), *cases.groupby("step")]:
        for method in ("raw", "ecc"):
            counts = np.bincount(group[f"rank_{method}"], minlength=MEMBERS + 1)
            hist += [
                {"step": step, "method": method, "rank": i, "count": int(c)}
                for i, c in enumerate(counts)
            ]
    pd.DataFrame(hist).to_csv(OUT / "rank_histograms.csv", index=False)

    # Spread and error of the raw ensemble at every step 0-48 h (test issue runs).
    raw_all = cube[test_index]
    full = np.isfinite(raw_all).all(-1) & np.isfinite(truth_all[test_index])
    lead_rows = []
    for k, step in enumerate(ALL_STEPS):
        ok = full[:, :, k]
        members = raw_all[:, :, k][ok].astype(float)
        y = truth_all[test_index][:, :, k][ok]
        jj = np.where(ok)[1]
        error = y - members.mean(-1)
        lead_rows.append(
            {
                "step": step,
                "spread_c": pd.Series(members.std(-1, ddof=1)).groupby(jj).mean().mean(),
                "rmse_c": np.sqrt(pd.Series(error**2).groupby(jj).mean()).mean(),
                "crps_raw_c": pd.Series(ensemble_crps(members, y)).groupby(jj).mean().mean(),
                "cases": int(ok.sum()),
            }
        )
    pd.DataFrame(lead_rows).to_csv(OUT / "spread_by_step.csv", index=False)

    # Parameters by step: medians over sites and issues (c and d enter squared, so take sizes).
    pd.DataFrame(
        [
            {
                "step": step,
                "b_median": np.nanmedian(params[:, :, k, 1]),
                "abs_c_median": np.nanmedian(np.abs(params[:, :, k, 2])),
                "abs_d_median": np.nanmedian(np.abs(params[:, :, k, 3])),
                "sigma_over_spread_median": np.nanmedian(
                    sigma[:, :, k] / np.sqrt(var[test_index][:, :, k])
                ),
            }
            for k, step in enumerate(STEPS)
        ]
    ).to_csv(OUT / "emos_parameters.csv", index=False)

    # Example for the figures: the deck's example site and target day (11 June 2025).
    example_site, example_day = args.example_site, pd.Timestamp(args.example_day)
    run = pd.Timestamp(example_day, tz="UTC") - pd.Timedelta(days=1)
    t, j = runs.get_loc(run), sites.get_loc(example_site)
    e = test.get_loc(run)
    hours = pd.date_range(run, run + pd.Timedelta(hours=48), freq="h")
    hourly = (
        ds.dataset(ERA5)
        .to_table(
            columns=["datetime", "t2m"],
            filter=(ds.field("site_code") == example_site)
            & (ds.field("datetime") >= pa.scalar(hours[0], type=pa.timestamp("ns", tz="UTC")))
            & (ds.field("datetime") <= pa.scalar(hours[-1], type=pa.timestamp("ns", tz="UTC"))),
        )
        .to_pandas()
        .set_index("datetime")
        .t2m.reindex(hours)
        - 273.15
    )
    station = stations[example_site].reindex(hours) if example_site in stations else None
    control = load_control(sites, test[0], test[-1])
    target_steps = control[:, :, 4:9]  # steps 24-48 h: the day-ahead target day
    inputs_summary = {
        "control_values": int(np.isfinite(target_steps).sum()),
        "heating_active_pct": float(100 * np.nanmean(target_steps < 15.5)),
        "cooling_active_pct": float(100 * np.nanmean(target_steps > 18)),
        "control_example_c": control[e, j].round(3).tolist(),
    }
    np.savez_compressed(
        OUT / "example.npz",
        steps=np.array(ALL_STEPS),
        raw=cube[t, j].astype(float),
        target_steps=np.array(STEPS),
        calibrated=calibrated[e, j],
        mu=mu[e, j],
        sigma=sigma[e, j],
        hours=(hours - run).total_seconds().to_numpy() / 3600,
        era5=hourly.to_numpy(),
        station=np.full(len(hours), np.nan) if station is None else station.to_numpy(float),
        control=control[e, j],
    )

    protocol = {
        "ensemble": "ECMWF IFS ENS open data, 00 UTC run of the issue day, 51 members, nearest grid point",
        "steps_hours": list(STEPS),
        "truth": "ERA5 2-m temperature at each site (interim/weather_reanalysis.parquet)",
        "validation_targets": list(VALIDATION),
        "test_targets": list(TEST),
        "windows_tried_runs": list(WINDOWS),
        "window_runs": window,
        "lag_days": LAG,
        "lag_check_days": args.lag,
        "min_window_share": MIN_SHARE,
        "emos": "mu = a + b (mean - window mean), sigma^2 = c^2 + d^2 variance, minimum CRPS, L-BFGS-B",
        "ecc": "ECC-Q, levels i/52, ties at random",
        "bootstrap": f"{DRAWS} draws of {BLOCK_DAYS}-day date blocks from {TEST[0]}, equal site weights",
        "station_check": station_summary,
        "control_inputs": inputs_summary,
        "example_day": str(example_day.date()),
        "seed": SEED,
        "runtime_s": round(time.time() - t0),
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(summarise(cases).query("step == 'all'").to_string())
    print(pd.DataFrame(paired).query("step == 'all'").to_string())
    print(json.dumps(station_summary, indent=2))
    print(check_table.query("season == 'all'").to_string())
    print(f"done in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------
# Stage: days (weather tree minus calendar tree on cold and hot forecast days)
# ---------------------------------------------------------------------------------------------


def class_masks(temp, change):
    """Forecast-day classes. Change: target-day mean minus the mean of the previous seven
    same-lead forecasts. Level: the issued daily mean (18 C is the cooling base)."""
    return {
        "Colder by 3 C or more": change <= -3,
        "Within 3 C": np.abs(change) < 3,
        "Warmer by 3 C or more": change >= 3,
        "Daily mean 5 C or less": temp <= 5,
        "Daily mean 5 to 18 C": (temp > 5) & (temp < 18),
        "Daily mean 18 C or more": temp >= 18,
    }


def days_stage(args):
    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/hospital_forecast"))
    sys.path.insert(0, str(PROJECT_ROOT / "results/papers/hospital_forecasting/revision"))
    from engineered_calibration import train_history
    from engineered_scores import SitePanel
    from horizon_design import path_for
    from uncertainty import crps
    from weather_analysis import weather_days

    t0 = time.time()
    out, a, test, candidate, keep, _ = train_history("main")
    hist = candidate[keep].reset_index(drop=True)
    panel = SitePanel(test, a)
    row = np.where(panel.mask)[0]
    if (len(row), test.day.iloc[row].nunique()) != (239703, 69):
        raise ValueError("Unexpected test panel")
    draws = np.random.default_rng(SEED).multinomial(
        panel.nb, np.full(panel.nb, 1 / panel.nb), size=DRAWS
    )
    reference = pd.read_csv(
        PROJECT_ROOT / "results/papers/hospital_forecasting/revision/weather_contrasts.csv"
    ).query("model == 'lgb_q_weather' and ref == 'lgb_q_calendar'")
    names = {
        "Colder by 3 C or more": "Cooling by at least 3 C",
        "Within 3 C": "Within 3 C",
        "Warmer by 3 C or more": "Warming by at least 3 C",
        "Daily mean 5 C or less": "At or below 5 C",
        "Daily mean 5 to 18 C": "From 5 to 18 C",
        "Daily mean 18 C or more": "At or above 18 C",
    }
    rows = []
    for lead in (1, 2):
        _, (current, previous) = weather_days(hist, test, a, lead)
        temp = current[row, 0]
        change = temp - previous[row, 0]
        loss = {
            name: crps(panel.y, np.load(path_for(out, name, lead), mmap_mode="r")[panel.mask])
            for name in ("lgb_q_weather", "lgb_q_calendar")
        }
        diff = loss["lgb_q_weather"] - loss["lgb_q_calendar"]
        total_den = panel.total  # (blocks, sites): all readings
        all_num = panel.collect(diff)
        all_contribution = 100 * np.mean(
            all_num.sum(0)[panel.active] / total_den.sum(0)[panel.active]
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            all_draws = 100 * np.nanmean(
                ((draws @ all_num) / (draws @ total_den))[:, panel.active], axis=1
            )
        for label, mask in class_masks(temp, change).items():
            num = panel.collect(np.where(mask, diff, 0))
            den = panel.collect(np.where(mask, panel.y, 0))
            ref_num = panel.collect(np.where(mask, loss["lgb_q_calendar"], 0))
            active = den.sum(0) > 0
            change_pp = 100 * np.mean(num.sum(0)[active] / den.sum(0)[active])
            ref_ncrps = 100 * np.mean(ref_num.sum(0)[active] / den.sum(0)[active])
            contribution = 100 * np.mean(num.sum(0)[panel.active] / total_den.sum(0)[panel.active])
            with np.errstate(invalid="ignore", divide="ignore"):
                within = 100 * np.nanmean((draws @ num) / (draws @ den), axis=1)
                share_draws = 100 * np.nanmean(
                    ((draws @ num) / (draws @ total_den))[:, panel.active], axis=1
                )
            old = reference[reference.lead.eq(lead) & reference.group.eq(names[label])].iloc[0]
            if not (
                np.isclose(old.delta_ncrps_pp, change_pp)
                and old.rows == mask.sum()
                and np.isclose(old.contribution_all_site_ncrps, contribution)
            ):
                raise ValueError(f"Does not reproduce weather_contrasts.csv: {label}, lead {lead}")
            rows.append(
                {
                    "lead": lead,
                    "group": label,
                    "readings": int(mask.sum()),
                    "share_readings_pct": 100 * mask.mean(),
                    "site_days": int(np.unique(row[mask]).size),
                    "dates": int(pd.Series(test.day.to_numpy()[row][mask]).nunique()),
                    "sites": int(active.sum()),
                    "calendar_ncrps": ref_ncrps,
                    "weather_ncrps": ref_ncrps + change_pp,
                    "change_pp": change_pp,
                    "change_lo": np.quantile(within, 0.025),
                    "change_hi": np.quantile(within, 0.975),
                    "contribution_pp": contribution,
                    "contribution_lo": np.quantile(share_draws, 0.025),
                    "contribution_hi": np.quantile(share_draws, 0.975),
                    "share_of_total_pct": 100 * contribution / all_contribution,
                    "total_change_pp": all_contribution,
                    "total_lo": np.quantile(all_draws, 0.025),
                    "total_hi": np.quantile(all_draws, 0.975),
                    "blocks": panel.nb,
                    "draws": DRAWS,
                }
            )
        print(f"lead {lead} done {time.time() - t0:.0f} s", flush=True)
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "weather_days.csv", index=False)
    print(frame.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["fit", "days"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lag", type=int, default=6, help="second lag for the release check")
    parser.add_argument("--example-site", default="RH8-51465")
    parser.add_argument("--example-day", default="2025-06-11")
    args = parser.parse_args()
    {"fit": fit_stage, "days": days_stage}[args.stage](args)


if __name__ == "__main__":
    main()
