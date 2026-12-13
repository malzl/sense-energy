"""Trained benchmarks: pooled quantile LightGBM at each lead (protocol section 4, "Trained").

    CUDA_VISIBLE_DEVICES="" nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/trees.py \
        --lead 1 --model lgb_long lgb_meter lgb_calendar --refit

Rules. One row per (case, target slot). Features use only ``hist``/``y`` rows at or before the
issue row ``last`` and calendar facts of the target day; values before a site's first original
reading count as missing. L = mean(hist[last-335 .. last]), floored at 0.1; level features and the
target are divided by L, and forecasts are multiplied back.

* lgb_meter: lead in half-hours (t - last - 1); last reading, mean of the last 6 h and of the last
  day, each /L; log1p(L); the 2 latest daily and 4 latest weekly same-slot lags that ended by the
  issue (newest = t - ceil((t - last) / period) * period), each /L.
* lgb_calendar: + clock and weekday sin/cos, bank-holiday flag of the target day.
* lgb_long: + median and IQR (/L) of the latest 4, 8 and 52 homologous weekly slots that ended by
  the issue; mean of the last 4 weeks / mean of the last 52 weeks (missing if the site has < 52
  weeks since its first original reading); the same slot 364 days earlier /L; share of original
  readings in the last 336 and last 48 slots; day-before- and day-after-holiday flags; holiday
  profile = the site's median ratio of original import on earlier weekday bank holidays (whose day
  ended before the issue) to original import at the same slot on the same weekday a week earlier
  (a further week back while that day is itself a bank holiday), by 6-hour band of the target slot;
  missing if no earlier holiday.

Fitting. Targets are original readings only. Seven quantile models (0.05 .. 0.95, objective
quantile) on all eligible usable training rows; early stopping on eligible usable validation rows
(patience 100, up to 3000 trees); learning rate 0.05, 63 leaves, 100 rows per leaf, 255 bins,
feature fraction 0.9, deterministic, seed 413, at most 8 threads (--threads). The 7 test
quantiles are sorted, multiplied by L, interpolated linearly to the 13 LEVELS and floored at zero.

Refit (lgb_long_refit; likewise lgb_long_temp_refit and lgb_long_tempclim_refit via
``--refit-model``). The test year is cut into 28-day blocks of target days from its first day. For each block the 7 models are refitted, with the static fit's best number of trees, on all
eligible targets (training, validation and test) whose day closed by the issue of the block's
first target day at this lead, and forecast the block's target days. Blocks are claimed through
lock files (parts in forecasts/dXX/.lgb_long_refit_blocks/), so several refit-only workers
(``--lead 1 2 7 14 --model --refit --threads 4``) can share the schedule; the worker that saves
the last part assembles lgb_long_refit.

Issued temperature (lead 1 only; ``--lead 1 --model lgb_long_temp lgb_long_tempclim --refit
--refit-model lgb_long_temp lgb_long_tempclim``). lgb_long_temp is lgb_long plus eight
temperature features from inputs/temperature_cases_d01.npz (weather.py): the issued temperature
(ECMWF IFS ENS control, 00 UTC run of the issue date) at the target slot; the target day's issued
mean, minimum and maximum over its 48 slots; the mean of the past (free-running issued) series over
the 336 slots ending at the issue row; target-day mean minus that past mean; heating degrees
max(0, 15.5 - T) and cooling degrees max(0, T - 18) at the target slot (degrees C, not divided by
L). lgb_long_tempclim is the placebo: the same eight features computed from the placebo arrays
(leave-own-year-out climatology of the same series) in place of every past and future value.
Settings, early stopping, refit schedule, seed and threads are those of lgb_long, so the
temperature columns are the only difference. Fit logs add each quantile's gain importance and the
mean gain share of the temperature features.

Receipt delay (protocol section 6; ``--lead 1 --model lgb_calendar --delay``): lgb_calendar refitted
at lead 1 with every case's last input moved to the 23:30 slot of the day before the issue day
(last - 33) for training, validation and test rows, eligibility unchanged; saved as
forecasts/delay_d01/lgb_calendar.npy in the order of inputs/delay.parquet.

Fit logs: results/experiments/hospital_forecast_v2/trees_dXX.json.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    LEADS,
    LEVELS,
    OUT,
    bank_holidays,
    load_cases,
    load_panel,
    save_forecast,
)

QUANTILES = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
MAX_TREES = 3000
PATIENCE = 100
REFIT_DAYS = 28
DELAY_SLOTS = 33  # 16:00 slot of the issue day -> 23:30 slot of the day before
THREADS = 8
PARAMS = dict(
    objective="quantile",
    metric="quantile",
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=100,
    max_bin=255,
    feature_fraction=0.9,
    deterministic=True,
    force_row_wise=True,
    seed=413,
    num_threads=THREADS,
    verbosity=-1,
)
METER = [
    "lead_halfhours",
    "last_reading",
    "mean_last_6h",
    "mean_last_day",
    "log_level",
    "daily_lag_1",
    "daily_lag_2",
    "weekly_lag_1",
    "weekly_lag_2",
    "weekly_lag_3",
    "weekly_lag_4",
]
CALENDAR = METER + ["clock_sin", "clock_cos", "weekday_sin", "weekday_cos", "holiday"]
LONG = CALENDAR + [
    "week_median_4",
    "week_iqr_4",
    "week_median_8",
    "week_iqr_8",
    "week_median_52",
    "week_iqr_52",
    "recent_vs_seasonal",
    "year_ago",
    "original_share_week",
    "original_share_day",
    "day_before_holiday",
    "day_after_holiday",
    "holiday_profile",
]
TEMP = [
    "temp_target",
    "temp_day_mean",
    "temp_day_min",
    "temp_day_max",
    "temp_past_week_mean",
    "temp_day_minus_past",
    "heating_degrees",
    "cooling_degrees",
]
WITH_TEMP = LONG + TEMP
MODELS = {
    "lgb_meter": METER,
    "lgb_calendar": CALENDAR,
    "lgb_long": LONG,
    "lgb_long_temp": WITH_TEMP,
    "lgb_long_tempclim": WITH_TEMP,
}
BASE_MODELS = ["lgb_meter", "lgb_calendar", "lgb_long"]
TEMP_SOURCE = {"lgb_long_temp": "issued", "lgb_long_tempclim": "placebo"}
REFIT_MODELS = ["lgb_long", "lgb_long_temp", "lgb_long_tempclim"]
DAY = pd.Timedelta(days=1)


def nan_quantiles(x, probs):
    """Linear-interpolation quantiles over the last axis, ignoring NaN (NaN if none finite)."""
    s = np.sort(x, axis=-1)
    n = np.isfinite(s).sum(axis=-1)
    out = []
    for p in probs:
        pos = p * np.maximum(n - 1, 0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.ceil(pos).astype(np.int64)
        vlo = np.take_along_axis(s, lo[..., None], axis=-1)[..., 0]
        vhi = np.take_along_axis(s, hi[..., None], axis=-1)[..., 0]
        v = vlo + (pos - lo) * (vhi - vlo)
        out.append(np.where(n > 0, v, np.nan))
    return out


def holiday_profiles(a, holidays):
    """Cumulative site median holiday/reference ratios by 6-hour band.

    Returns the holiday dates used and an array (H + 1, 4, sites): entry k uses the first k holidays.
    """
    day = pd.DatetimeIndex(pd.to_datetime(a["day"]))
    starts = pd.Series(np.flatnonzero(a["slot"] == 0), index=day[a["slot"] == 0])
    hset = set(holidays)
    used, ratios = [], []
    for h in holidays:
        ref = h - 7 * DAY
        while ref in hset:
            ref -= 7 * DAY
        if h not in starts.index or ref not in starts.index:
            continue
        rows_h = starts[h] + np.arange(48)
        rows_r = starts[ref] + np.arange(48)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = a["y"][rows_h].astype("float64") / a["y"][rows_r].astype("float64")
        used.append(h)
        ratios.append(r.reshape(4, 12, -1))
    R = np.stack(ratios)  # (H, band, 12 slots, sites)
    med = np.full((len(used) + 1, 4, R.shape[-1]), np.nan)
    for k in range(1, len(used) + 1):
        block = R[:k].transpose(1, 0, 2, 3).reshape(4, k * 12, -1)
        med[k] = nan_quantiles(np.moveaxis(block, 1, -1), [0.5])[0]
    return pd.DatetimeIndex(used), med


class Features:
    """Feature rows (case x 48 target slots) for one lead."""

    def __init__(self, a, lead):
        self.a = a
        self.lead = lead
        self.hist = a["hist"]
        self.start = np.argmax(np.isfinite(a["y"]), axis=0)  # first original reading per site
        h64 = a["hist"].astype("float64")
        self.csum = np.vstack([np.zeros((1, h64.shape[1])), np.cumsum(h64, axis=0)])
        ok = np.isfinite(a["y"]).astype(np.int32)
        self.ccount = np.vstack([np.zeros((1, ok.shape[1]), np.int32), np.cumsum(ok, axis=0)])
        self.holidays = bank_holidays()
        self.hol_dates, self.hol_profile = holiday_profiles(a, self.holidays)

    def window_mean(self, last, j, width):
        return (self.csum[last + 1, j] - self.csum[last + 1 - width, j]) / width

    def at(self, rows, j):
        """hist at rows for sites j (broadcast), NaN before the site's first original reading."""
        jb = np.broadcast_to(j, rows.shape)
        v = self.hist[np.maximum(rows, 0), jb].astype("float32")
        return np.where(rows >= self.start[jb], v, np.nan)

    def build(self, c, chunk=8000):
        parts = [self._build(c.iloc[i : i + chunk]) for i in range(0, len(c), chunk)]
        X = np.concatenate([p[0] for p in parts])
        L = np.concatenate([p[1] for p in parts])
        y = np.concatenate([p[2] for p in parts])
        return X, L, y

    def _build(self, c):
        n = len(c)
        j = c.j.to_numpy()
        jc = j[:, None]
        last = c["last"].to_numpy()
        lc = last[:, None]
        t = c["first"].to_numpy()[:, None] + np.arange(48)
        L = np.maximum(self.window_mean(last, j, 336), 0.1)
        Lc = L[:, None]
        f = {}

        def wide(v):
            return np.broadcast_to(np.asarray(v, dtype="float32").reshape(n, -1), (n, 48))

        f["lead_halfhours"] = wide(t - lc - 1)
        f["last_reading"] = wide(self.hist[last, j] / L)
        f["mean_last_6h"] = wide(self.window_mean(last, j, 12) / L)
        f["mean_last_day"] = wide(self.window_mean(last, j, 48) / L)
        f["log_level"] = wide(np.log1p(L))
        newest_d = t - ((t - lc + 47) // 48) * 48
        newest_w = t - ((t - lc + 335) // 336) * 336
        for k in range(2):
            f[f"daily_lag_{k + 1}"] = self.at(newest_d - 48 * k, jc) / Lc
        for k in range(4):
            f[f"weekly_lag_{k + 1}"] = self.at(newest_w - 336 * k, jc) / Lc

        slot = np.arange(48)
        wd = c.weekday.to_numpy()
        f["clock_sin"] = wide(np.tile(np.sin(2 * np.pi * slot / 48), (n, 1)))
        f["clock_cos"] = wide(np.tile(np.cos(2 * np.pi * slot / 48), (n, 1)))
        f["weekday_sin"] = wide(np.sin(2 * np.pi * wd / 7))
        f["weekday_cos"] = wide(np.cos(2 * np.pi * wd / 7))
        f["holiday"] = wide(c.holiday.to_numpy())

        weeks = self.at(newest_w[:, :, None] - 336 * np.arange(52), jc[:, :, None]) / Lc[:, :, None]
        for span in (4, 8, 52):
            q25, q50, q75 = nan_quantiles(weeks[:, :, :span], [0.25, 0.5, 0.75])
            f[f"week_median_{span}"] = q50
            f[f"week_iqr_{span}"] = q75 - q25
        recent = self.window_mean(last, j, 4 * 336)
        seasonal = self.window_mean(last, j, 52 * 336)
        enough = last - 52 * 336 + 1 >= self.start[j]
        with np.errstate(invalid="ignore", divide="ignore"):
            f["recent_vs_seasonal"] = wide(np.where(enough, recent / seasonal, np.nan))
        f["year_ago"] = self.at(t - 364 * 48, jc) / Lc
        f["original_share_week"] = wide(
            (self.ccount[last + 1, j] - self.ccount[last - 335, j]) / 336
        )
        f["original_share_day"] = wide((self.ccount[last + 1, j] - self.ccount[last - 47, j]) / 48)
        f["day_before_holiday"] = wide((c.day + DAY).isin(self.holidays).to_numpy())
        f["day_after_holiday"] = wide((c.day - DAY).isin(self.holidays).to_numpy())
        issue_day = (c.day - self.lead * DAY).to_numpy()
        k = np.searchsorted(
            self.hol_dates.to_numpy(), issue_day, side="left"
        )  # holidays < issue day
        band = np.arange(48) // 12
        f["holiday_profile"] = self.hol_profile[k[:, None], band[None, :], jc].astype("float32")

        X = np.stack([np.asarray(f[name], dtype="float32") for name in LONG], axis=-1).reshape(
            -1, len(LONG)
        )
        y = (self.a["y"][t, jc] / Lc).astype("float32").reshape(-1)
        return X, L, y


def to_levels(q7):
    """Linear interpolation from the 7 fitted quantiles to the 13 LEVELS."""
    idx = np.clip(np.searchsorted(QUANTILES, LEVELS, side="right") - 1, 0, len(QUANTILES) - 2)
    w = (LEVELS - QUANTILES[idx]) / (QUANTILES[idx + 1] - QUANTILES[idx])
    return q7[..., idx] + w * (q7[..., idx + 1] - q7[..., idx])


def finish(raw, L):
    """Sorted 7-quantile predictions in level units -> (cases, 48, 13) kWh."""
    q7 = np.sort(raw.reshape(len(L), 48, len(QUANTILES)), axis=-1) * L[:, None, None]
    return np.maximum(to_levels(q7), 0)


def update_log(lead, key, value):
    """Set one key of the lead's fit log (file-locked: refit workers may share a lead)."""
    path = OUT / f"trees_d{lead:02d}.json"
    with open(OUT / f".trees_d{lead:02d}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        log = json.loads(path.read_text()) if path.exists() else {}
        log[key] = value
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(log, indent=2, default=str))
        tmp.replace(path)
    return log


def fit_static(name, lead, X, names, y, L, rows, test_rows):
    """Seven early-stopped quantile models; X columns are named by ``names``."""
    cols = [names.index(c) for c in MODELS[name]]
    t0 = time.monotonic()
    tr, va = rows["train"], rows["validation"]
    dtr = lgb.Dataset(X[tr][:, cols], label=y[tr], feature_name=MODELS[name], free_raw_data=True)
    dva = lgb.Dataset(X[va][:, cols], label=y[va], reference=dtr, free_raw_data=True)
    Xte = X[test_rows][:, cols]
    raw = np.empty((len(Xte), len(QUANTILES)), "float64")
    vraw = np.empty((int(va.sum()), len(QUANTILES)), "float64")
    fits = {}
    for i, alpha in enumerate(QUANTILES):
        t1 = time.monotonic()
        grown = []

        def count(env, grown=grown):
            grown.append(env.iteration + 1)

        count.order = 0  # before early stopping, so the stopping round is counted
        booster = lgb.train(
            {**PARAMS, "alpha": float(alpha)},
            dtr,
            num_boost_round=MAX_TREES,
            valid_sets=[dva],
            valid_names=["validation"],
            callbacks=[count, lgb.early_stopping(PATIENCE, verbose=False)],
        )
        best = int(booster.best_iteration) or booster.current_iteration()
        raw[:, i] = booster.predict(Xte, num_iteration=best, num_threads=THREADS)
        vraw[:, i] = booster.predict(X[va][:, cols], num_iteration=best, num_threads=THREADS)
        fits[f"{alpha:g}"] = {
            "best_iteration": best,
            "trees_grown": grown[-1],
            "stopped_early": grown[-1] < MAX_TREES or best <= MAX_TREES - PATIENCE,
            "validation_pinball_level_units": float(booster.best_score["validation"]["quantile"]),
            "seconds": round(time.monotonic() - t1, 1),
            "gain": dict(
                zip(
                    MODELS[name],
                    map(float, booster.feature_importance(importance_type="gain", iteration=best)),
                    strict=False,
                )
            ),
        }
        print(
            f"d{lead:02d} {name} q{alpha:g} best {best} grown {grown[-1]} "
            f"loss {fits[f'{alpha:g}']['validation_pinball_level_units']:.5f} "
            f"{fits[f'{alpha:g}']['seconds']}s",
            flush=True,
        )
    # Validation WIS of the sorted quantiles, in level units (all rows equal weight).
    vq = np.sort(vraw, axis=1)
    d = y[va][:, None] - vq
    vwis = 2 * np.mean(np.maximum(QUANTILES * d, (QUANTILES - 1) * d))
    entry = {
        "features": MODELS[name],
        "train_rows": int(tr.sum()),
        "validation_rows": int(va.sum()),
        "train_cases": int(rows["train_cases"]),
        "validation_cases": int(rows["validation_cases"]),
        "test_rows": int(len(Xte)),
        "quantiles": fits,
        "any_cap_hit": not all(v["stopped_early"] for v in fits.values()),
        "validation_wis_level_units": float(vwis),
        "seconds": round(time.monotonic() - t0, 1),
    }
    # Gain share: each quantile's total gain normalised to 1, averaged over the 7 quantiles.
    share = np.mean(
        [np.array(list(v["gain"].values())) / sum(v["gain"].values()) for v in fits.values()],
        axis=0,
    )
    entry["gain_share_mean"] = dict(zip(MODELS[name], map(float, share), strict=False))
    temp = [k for k in MODELS[name] if k in TEMP]
    if temp:
        entry["temperature_gain_share_mean"] = float(sum(entry["gain_share_mean"][k] for k in temp))
    return raw, entry


def fit_refit(name, lead, X, names, y, L, c, test_mask, best):
    """28-day refit schedule over the test year for one model (lgb_long or a temperature variant).

    Blocks are independent fits; workers claim them through lock files, save one part per block,
    and whichever worker finds every part present assembles the forecast.
    """
    cols = [names.index(n) for n in MODELS[name]]
    parts = OUT / "forecasts" / f"d{lead:02d}" / f".{name}_refit_blocks"
    parts.mkdir(parents=True, exist_ok=True)
    test = c[test_mask]
    tdays = test.day.to_numpy()
    d0 = pd.Timestamp(tdays.min())
    block = ((pd.DatetimeIndex(tdays) - d0).days // REFIT_DAYS).to_numpy()
    test_pos = np.flatnonzero(test_mask)  # case index within c
    case_rows = np.arange(len(c) * 48).reshape(len(c), 48)
    finite = np.isfinite(y)
    closes = (c.day + DAY).to_numpy()
    eligible = c.eligible.to_numpy()
    for b in np.unique(block):
        part, lock = parts / f"{b:02d}.npy", parts / f"{b:02d}.lock"
        if part.exists():
            continue
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t1 = time.monotonic()
        first_day = d0 + pd.Timedelta(days=int(b) * REFIT_DAYS)
        issue = first_day - lead * DAY + pd.Timedelta(hours=16, minutes=30)
        use = eligible & (closes <= issue.to_datetime64())
        tr = np.zeros(len(y), bool)
        tr[case_rows[use].ravel()] = True
        tr &= finite
        dtr = lgb.Dataset(
            X[tr][:, cols], label=y[tr], feature_name=MODELS[name], free_raw_data=True
        )
        sel = block == b
        rows = case_rows[test_pos[sel]].ravel()
        Xte = X[rows][:, cols]
        raw = np.empty((len(rows), len(QUANTILES)))
        for i, alpha in enumerate(QUANTILES):
            booster = lgb.train(
                {**PARAMS, "alpha": float(alpha)}, dtr, num_boost_round=best[f"{alpha:g}"]
            )
            raw[:, i] = booster.predict(Xte, num_threads=THREADS)
        entry = {
            "block": int(b),
            "first_target_day": str(first_day.date()),
            "refit_issue": str(issue),
            "train_cases": int(use.sum()),
            "train_rows": int(tr.sum()),
            "last_closed_target_day": str(pd.Timestamp(c.day[use].max()).date()),
            "forecast_cases": int(sel.sum()),
            "threads": THREADS,
            "seconds": round(time.monotonic() - t1, 1),
        }
        tmp = parts / f"{b:02d}.tmp.npy"
        np.save(tmp, finish(raw, L[test_pos[sel]]).astype("float32"))
        tmp.replace(part)
        (parts / f"{b:02d}.json").write_text(json.dumps(entry))
        print(
            f"d{lead:02d} {name} refit block {b} issue {issue} rows {tr.sum()} {entry['seconds']}s",
            flush=True,
        )
    blocks = np.unique(block)
    if not all(
        (parts / f"{b:02d}.npy").exists() and (parts / f"{b:02d}.json").exists() for b in blocks
    ):
        return None, None
    out = np.empty((len(test), 48, len(LEVELS)), "float32")
    entries = []
    for b in blocks:
        out[block == b] = np.load(parts / f"{b:02d}.npy")
        entries.append(json.loads((parts / f"{b:02d}.json").read_text()))
    return out, {
        "blocks": entries,
        "trees": best,
        "process_seconds": round(sum(e["seconds"] for e in entries), 1),
    }


def temperature_features(cases, pos, c, variant, lead):
    """Temperature features (len(c) * 48, len(TEMP)) from inputs/temperature_cases_dXX.npz.

    ``cases`` is cases/dXX.parquet (the file's row order), ``pos`` the rows of it that make up
    ``c``. ``variant`` ``issued``: future and past; ``placebo``: future_clim and past_clim, where
    row r takes the leave-own-year-out layer past_clim[year[r]].
    """
    with np.load(OUT / "inputs" / f"temperature_cases_d{lead:02d}.npz") as f:
        for k in ("j", "first", "last"):
            assert np.array_equal(f[k], cases[k].to_numpy()), k
        assert np.array_equal(f["day"], cases.day.to_numpy())
        if variant == "issued":
            target = f["future"][pos].astype("float64")
            layers = f["past"][None].astype("float64")
            layer = np.zeros(len(pos), int)
        else:
            target = f["future_clim"][pos].astype("float64")
            layers = f["past_clim"].astype("float64")
            layer = f["year"][pos].astype(int)
    j = c.j.to_numpy()
    last = c["last"].to_numpy()
    ok = np.isfinite(layers)
    zero = np.zeros((layers.shape[0], 1, layers.shape[2]))
    csum = np.concatenate([zero, np.cumsum(np.where(ok, layers, 0), axis=1)], axis=1)
    cnum = np.concatenate([zero, np.cumsum(ok, axis=1)], axis=1)
    n = cnum[layer, last + 1, j] - cnum[layer, last - 335, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        past_mean = np.where(
            n > 0, (csum[layer, last + 1, j] - csum[layer, last - 335, j]) / n, np.nan
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-missing rows stay missing
        day_mean = np.nanmean(target, axis=1)
        day_min = np.nanmin(target, axis=1)
        day_max = np.nanmax(target, axis=1)

    def wide(v):
        return np.broadcast_to(v[:, None], target.shape)

    feats = [
        target,
        wide(day_mean),
        wide(day_min),
        wide(day_max),
        wide(past_mean),
        wide(day_mean - past_mean),
        np.maximum(15.5 - target, 0),
        np.maximum(target - 18.0, 0),
    ]
    return np.stack(feats, axis=-1).reshape(-1, len(TEMP)).astype("float32")


def save_delay(model, q):
    """Receipt-delay forecasts, same checks and row order as common.save_forecast at lead 1."""
    q = np.maximum(np.sort(np.asarray(q, dtype="float32"), axis=-1), 0)
    if q.shape[1:] != (48, len(LEVELS)) or not np.isfinite(q).all():
        raise ValueError(f"{model}: bad delay forecast {q.shape}")
    path = OUT / "forecasts" / "delay_d01"
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / f"{model}.tmp.npy"
    np.save(tmp, q)
    tmp.replace(path / f"{model}.npy")


def run(lead, models, refit, delay=False, refit_models=("lgb_long",)):
    t0 = time.monotonic()
    a, _ = load_panel()
    cases = load_cases(lead)
    keep = (cases.eligible & cases.split.isin(["train", "validation", "test"])).to_numpy()
    pos = np.flatnonzero(keep)  # rows of cases/dXX.parquet used here, in order
    c = cases[keep].reset_index(drop=True)
    test_mask = c.split.eq("test").to_numpy()
    expected = cases[cases.split.eq("test") & cases.eligible].reset_index(drop=True)
    assert (c[test_mask].reset_index(drop=True)[["day", "j"]] == expected[["day", "j"]]).all().all()
    if delay:
        # Receipt delay: the last input is the 23:30 slot of the day before the issue day.
        assert lead == 1 and not refit
        c["last"] = c["last"] - DELAY_SLOTS
        ref = pd.read_parquet(OUT / "inputs" / "delay.parquet")
        got = c[test_mask].reset_index(drop=True)
        assert (got[["day", "j", "last"]].to_numpy() == ref[["day", "j", "last"]].to_numpy()).all()
    feats = Features(a, lead)
    X, L, y = feats.build(c)
    print(f"d{lead:02d} features {X.shape} in {time.monotonic() - t0:.0f}s", flush=True)
    finite = np.isfinite(y)
    rows = {}
    for split in ("train", "validation"):
        m = (c.split.eq(split) & c.usable).to_numpy()
        rows[split] = np.repeat(m, 48) & finite
        rows[f"{split}_cases"] = m.sum()
    test_rows = np.repeat(test_mask, 48)
    L_test = L[test_mask]
    mats = {}

    def matrix(name):
        """Feature matrix and column names for a model (temperature columns appended if needed)."""
        if name not in TEMP_SOURCE:
            return X, LONG
        variant = TEMP_SOURCE[name]
        if variant not in mats:
            assert lead == 1, "temperature inputs exist for lead 1 only"
            T = temperature_features(cases, pos, c, variant, lead)
            mats[variant] = np.concatenate([X, T], axis=1)
            print(
                f"d{lead:02d} temperature features ({variant}) missing share "
                f"{np.isnan(T).mean():.4f}",
                flush=True,
            )
        return mats[variant], WITH_TEMP

    if delay:
        for name in models:
            raw, entry = fit_static(name, lead, X, LONG, y, L, rows, test_rows)
            save_delay(name, finish(raw, L_test))
            entry["receipt_delay_slots"] = DELAY_SLOTS
            entry["feature_seconds"] = round(time.monotonic() - t0, 1)
            update_log(lead, f"{name}_delay", entry)
        return
    logfile = OUT / f"trees_d{lead:02d}.json"
    if models and not (logfile.exists() and "setup" in json.loads(logfile.read_text())):
        update_log(
            lead,
            "setup",
            {
                "lead": lead,
                "cases_eligible": len(c),
                "test_cases": int(test_mask.sum()),
                "max_trees": MAX_TREES,
                "patience": PATIENCE,
                "params": PARAMS,
                "quantiles": QUANTILES.tolist(),
                "holiday_dates_in_profile": [str(d.date()) for d in feats.hol_dates],
                "feature_seconds": round(time.monotonic() - t0, 1),
            },
        )
    for name in models:
        Xm, names = matrix(name)
        raw, entry = fit_static(name, lead, Xm, names, y, L, rows, test_rows)
        if name in TEMP_SOURCE:
            entry["temperature_source"] = TEMP_SOURCE[name]
        save_forecast(name, lead, finish(raw, L_test))
        update_log(lead, name, entry)
    for name in refit_models if refit else []:
        log = json.loads((OUT / f"trees_d{lead:02d}.json").read_text())
        while name not in log:  # a refit worker may start before the static fit is logged
            time.sleep(60)
            log = json.loads((OUT / f"trees_d{lead:02d}.json").read_text())
        best = {k: v["best_iteration"] for k, v in log[name]["quantiles"].items()}
        Xm, names = matrix(name)
        q, entry = fit_refit(name, lead, Xm, names, y, L, c, test_mask, best)
        if q is not None:
            save_forecast(f"{name}_refit", lead, q)
            entry["assembled_at_utc"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M:%S")
            update_log(lead, f"{name}_refit", entry)
            print(f"d{lead:02d} {name}_refit assembled", flush=True)


TEMP_PAIRS = [
    ("lgb_long_temp", "lgb_long"),
    ("lgb_long_tempclim", "lgb_long"),
    ("lgb_long_temp_refit", "lgb_long_refit"),
    ("lgb_long_tempclim_refit", "lgb_long_refit"),
    ("lgb_long_temp", "lgb_long_tempclim"),
    ("lgb_long_temp_refit", "lgb_long_tempclim_refit"),
    ("large_c32768_temp", "lgb_long_temp_refit"),
    ("large_c32768_tempclim", "lgb_long_tempclim_refit"),
    # context: the foundation-model arm on the same panel
    ("large_c32768_temp", "large_c32768_flag"),
    ("large_c32768_temp", "large_c32768_tempclim"),
    ("large_c32768_tempclim", "large_c32768_flag"),
]


def score_temperature(lead=1, block_days=14):
    """Paired scaled-WIS contrasts of the temperature variants on all eligible test cases."""
    from score import Panel, test_cases

    a, roster = load_panel()
    cases = test_cases(lead)
    panel = Panel(cases, a, roster, block_days=block_days)
    folder = OUT / "forecasts" / f"d{lead:02d}"
    loss = {}
    rows = []
    for m1, m2 in TEMP_PAIRS:
        for m in (m1, m2):
            if m not in loss:
                q = np.load(folder / f"{m}.npy")
                assert len(q) == len(cases), m
                loss[m] = panel.losses(q)["wis"]
        r = panel.paired(loss[m1], loss[m2])
        rows.append(
            dict(
                lead=lead,
                a=m1,
                b=m2,
                wis_a=panel.scaled(loss[m1]),
                wis_b=panel.scaled(loss[m2]),
                block_days=block_days,
                **r,
            )
        )
    t = pd.DataFrame(rows)
    (OUT / "scores").mkdir(exist_ok=True)
    t.to_csv(OUT / "scores" / f"trees_temperature_pairs_d{lead:02d}.csv", index=False)
    update_log(
        lead,
        "temperature_pairs",
        {
            "contrast": "a minus b, scaled WIS in percent of the site's pre-test mean import; "
            "negative = a better",
            "cases": "every eligible test case at the lead (all have a complete issued path)",
            "inference": f"score.Panel.paired, {block_days}-day blocks, 3,999 draws",
            "rows": rows,
        },
    )
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lead", type=int, nargs="+", default=list(LEADS))
    p.add_argument("--model", nargs="*", default=BASE_MODELS, choices=list(MODELS))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--refit-model", nargs="+", default=["lgb_long"], choices=REFIT_MODELS)
    p.add_argument("--threads", type=int, default=THREADS, help="LightGBM threads (at most 8)")
    p.add_argument("--delay", action="store_true", help="receipt-delay sensitivity (lead 1)")
    p.add_argument(
        "--score-temperature",
        action="store_true",
        help="paired contrasts of the temperature variants (lead 1), then exit",
    )
    args = p.parse_args()
    THREADS = min(args.threads, 8)
    PARAMS["num_threads"] = THREADS
    if args.score_temperature:
        score_temperature(1)
        raise SystemExit
    for lead in args.lead:
        run(lead, args.model, args.refit, args.delay, args.refit_model)
