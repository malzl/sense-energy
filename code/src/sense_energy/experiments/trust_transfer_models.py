"""Frozen target-only Chronos-2 forecasts for the held-out-trust experiment.

Input readings are observed kW on the UTC half-hour grid. The forecast for a local
date is issued at 16:30 the day before. Its context ends with the 16:00 reading.
Each series is forecast independently, leaving holes in the history for the model's
native missing-value mask. No target-trust tuning or cross-series inference takes place.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..compute import autocast, configure_torch, inference_dtype, select_device
from ..logging_utils import get_logger
from ..models.foundation import CHRONOS2
from .forecast_probe import predict

logger = get_logger(__name__)
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
WEEKS = (2, 6, 12)
QUANTILES = [0.1, 0.5, 0.9]
QCOLS = ["q10", "q50", "q90"]
COV_QUANTILES = [0.1, 0.25, 0.5, 0.65, 0.7, 0.75, 0.9]
COV_QCOLS = ["q10", "q25", "q50", "q65", "q70", "q75", "q90"]
METADATA = b"sense_energy_trust_transfer"


def _checkpoint(device: str, threads: int):
    """Open a pinned, already-downloaded checkpoint. Local input data stay on this machine."""
    from chronos import BaseChronosPipeline
    from huggingface_hub import snapshot_download

    configure_torch(threads=threads)
    path = snapshot_download(CHRONOS2, revision=REVISION, local_files_only=True)
    pipe = BaseChronosPipeline.from_pretrained(
        path, device_map=device, torch_dtype=inference_dtype(device), local_files_only=True
    )
    pipe.model.eval()
    return pipe


def _input_digest(values, sites, origins, allowed, weeks):
    """Identity includes only metering values available inside the relevant context windows."""
    digest = hashlib.sha256(json.dumps(list(sites)).encode())
    for origin, keep in zip(origins, allowed, strict=True):
        digest.update(origin.target_day.isoformat().encode())
        digest.update(keep.tobytes())
        start, stop = origin.history_start[weeks], origin.history_stop
        context = np.ascontiguousarray(values[start:stop, keep].T, dtype="<f4")
        digest.update(np.asarray([context.shape[-1], len(origin.target_pos)], dtype="<i8"))
        digest.update(context)
    return digest.hexdigest()


def _cache_read(path, settings):
    if not path.exists():
        return None
    metadata = pq.read_schema(path).metadata or {}
    if metadata.get(METADATA) == settings:
        wide = pd.read_parquet(path)
        return wide["q50"]
    return None


def _cache_write(path, wide, settings):
    table = pa.Table.from_pandas(wide, preserve_index=True)
    table = table.replace_schema_metadata({**table.schema.metadata, METADATA: settings})
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _forecast(pipe, context, horizon, device, batch_size):
    """Retry a smaller batch on CUDA OOM, preserving the same independent site forecasts."""
    import torch

    if context.shape[-1] > pipe.model_context_length:
        raise ValueError("Chronos-2 checkpoint would truncate the requested history")
    while True:
        try:
            with autocast(device):
                quantiles, _ = predict(
                    pipe, context, horizon, QUANTILES, batch_size=batch_size, cross_learning=False
                )
            return quantiles, batch_size
        except torch.OutOfMemoryError:
            if not device.startswith("cuda") or batch_size <= 1:
                raise
        torch.cuda.empty_cache()
        batch_size = max(1, batch_size // 2)
        logger.warning("Chronos-2 GPU memory limit reached; retrying at batch size %d", batch_size)


def run_chronos(
    observed_kw: pd.DataFrame,
    eligible: pd.DataFrame,
    output_dir: str | Path,
    *,
    windows: tuple[int, ...] = WEEKS,
    device: str | None = None,
    batch_size: int = 128,
    threads: int = 8,
) -> dict[int, pd.DataFrame]:
    """Return UTC target × site median forecasts in kW for each target history length.

    `eligible` is a boolean date × site table indexed by unzoned local target dates.
    Pass a single window and its corresponding eligibility table to evaluate a
    budget-specific cohort. The atomic Parquet caches in `output_dir` have a (quantile, site_code)
    column index for q10/q50/q90. The input digest, model revision, numeric backend
    and package versions are stored in the schema metadata. The raw data are never
    persisted by this function.
    """
    from .trust_transfer_data import transfer_origins

    if not windows or len(set(windows)) != len(windows) or not set(windows).issubset(WEEKS):
        raise ValueError(f"Expected distinct context windows chosen from {WEEKS}")
    if not isinstance(observed_kw.index, pd.DatetimeIndex) or observed_kw.index.tz is None:
        raise ValueError("Observed demand must use a timezone-aware half-hour index")
    index = observed_kw.index.tz_convert("UTC")
    if not (index[1:] - index[:-1] == pd.Timedelta(minutes=30)).all():
        raise ValueError("Observed demand must use a complete ordered half-hour grid")
    if not observed_kw.columns.is_unique or not eligible.columns.is_unique or batch_size < 1:
        raise ValueError("Sites must be unique and batch size positive")
    days = pd.DatetimeIndex(eligible.index)
    if days.empty or days.tz is not None or not days.is_unique or not days.equals(days.normalize()):
        raise ValueError("Eligibility index must contain unique local dates at midnight")
    if eligible.isna().any().any() or not all(
        pd.api.types.is_bool_dtype(v) for v in eligible.dtypes
    ):
        raise ValueError("Eligibility must contain boolean decisions for every date and site")
    eligible = eligible.sort_index()
    sites = eligible.columns
    values = observed_kw.loc[:, sites].to_numpy(dtype="float32")
    allowed = eligible.to_numpy(dtype=bool)
    schedule = transfer_origins(index, str(days.min().date()), str(days.max().date()), 1)
    by_day = {o.target_day: o for o in schedule}
    origins = [by_day[d] for d in eligible.index]
    positions = np.concatenate([o.target_pos for o in origins])
    target_index = index[positions]
    device = device or select_device()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = pd.MultiIndex.from_product([QCOLS, sites], names=["quantile", "site_code"])
    pipe = None
    medians = {}
    for weeks in windows:
        spec = {
            "protocol": 1,
            "model": CHRONOS2,
            "revision": REVISION,
            "chronos": version("chronos-forecasting"),
            "torch": version("torch"),
            "dtype": str(inference_dtype(device)),
            "backend": device.split(":")[0],
            "weeks": weeks,
            "quantiles": QUANTILES,
            "input": _input_digest(values, sites, origins, allowed, weeks),
        }
        settings = json.dumps(spec, sort_keys=True).encode()
        path = output_dir / f"chronos2_{weeks}w.parquet"
        cached = _cache_read(path, settings)
        if cached is not None:
            medians[weeks] = cached
            continue
        if pipe is None:
            pipe = _checkpoint(device, threads)
        storage = np.full((len(positions), len(QUANTILES), len(sites)), np.nan, "float32")
        offset = 0
        for origin, keep in zip(origins, allowed, strict=True):
            n = len(origin.target_pos)
            if keep.any():
                start, stop = origin.history_start[weeks], origin.history_stop
                context = np.ascontiguousarray(values[start:stop, keep].T)
                if not np.isfinite(context).any(axis=1).all():
                    raise ValueError(
                        f"Eligible site has no {weeks}-week history for {origin.target_day}"
                    )
                # stop is the first period after the final completed meter reading.
                steps = origin.target_pos - stop
                if steps.min() < 0:
                    raise ValueError("Target overlaps the model's observed history")
                q, batch_size = _forecast(pipe, context, int(steps[-1] + 1), device, batch_size)
                selected = q[:, steps]
                if not np.isfinite(selected).all():
                    raise ValueError("Chronos-2 produced a non-finite eligible forecast")
                storage[offset : offset + n][:, :, keep] = selected.transpose(1, 2, 0)
            offset += n
        wide = pd.DataFrame(
            storage.reshape(len(positions), -1), index=target_index, columns=columns
        )
        _cache_write(path, wide, settings)
        medians[weeks] = wide["q50"]
        logger.info("Stored %s (%d eligible site-days)", path, int(allowed.sum()))
    return medians


def _smooth_ifs_interp(
    target_ns: np.ndarray, valid_ns: np.ndarray, vals: np.ndarray, fallback: float = 0.0
) -> np.ndarray:
    """Natural cubic spline interpolation across 6-hourly IFS forecast steps (clamped within ±1.5
    of grid extrema) so afternoon diurnal Tmax peaks are not clipped by linear interpolation."""
    from scipy.interpolate import CubicSpline

    ok = np.isfinite(vals) & np.isfinite(valid_ns)
    if not ok.any():
        return np.full(len(target_ns), fallback, dtype="float32")
    valid_ns = valid_ns[ok]
    vals = vals[ok]
    valid_ns, uniq = np.unique(valid_ns, return_index=True)
    vals = vals[uniq]
    if len(valid_ns) == 1:
        return np.full(len(target_ns), float(vals[0]), dtype="float32")
    if len(valid_ns) < 4:
        return np.interp(target_ns, valid_ns, vals).astype("float32")
    x = (valid_ns - valid_ns[0]) / 3.6e12  # hours from run start
    xq = (target_ns - valid_ns[0]) / 3.6e12
    cs = CubicSpline(x, vals, bc_type="natural", extrapolate=False)
    out = cs(xq)
    lin = np.interp(target_ns, valid_ns, vals)
    out = np.where(np.isfinite(out), out, lin)
    lo, hi = float(np.min(vals)) - 1.5, float(np.max(vals)) + 1.5
    return np.clip(out, lo, hi).astype("float32")


def load_transfer_weather(
    observed_kw: pd.DataFrame,
    origins: list,
    interim_dir: Path | None = None,
) -> dict:
    """Load strictly causal historical ERA5 weather and 00 UTC D-1 IFS ensemble-mean forecasts
    aligned to ``observed_kw`` and ``origins``."""
    from ..config import INTERIM_DIR, LOCAL_TZ
    from .features import _holiday_set

    interim_dir = Path(interim_dir or INTERIM_DIR)
    index = observed_kw.index.tz_convert("UTC")
    sites = list(observed_kw.columns)
    grid_ns = index.asi8
    n_t, n_s = len(index), len(sites)

    era = pd.read_parquet(
        interim_dir / "weather_reanalysis.parquet",
        columns=["site_code", "datetime", "t2m", "u10", "v10"],
    )
    era = era[era["site_code"].isin(sites)].copy()
    era["t2m"] = era["t2m"] - 273.15
    era["wind"] = np.hypot(era["u10"], era["v10"])
    era_t2m = np.full((n_t, n_s), np.nan, dtype="float32")
    era_wind = np.full((n_t, n_s), np.nan, dtype="float32")
    for j, s in enumerate(sites):
        g = era[era["site_code"] == s].sort_values("datetime")
        if not g.empty:
            x_ns = pd.DatetimeIndex(pd.to_datetime(g["datetime"], utc=True)).asi8
            # Interpolate only inside the observed ERA5 span
            in_span = (grid_ns >= x_ns[0]) & (grid_ns <= x_ns[-1])
            era_t2m[in_span, j] = np.interp(grid_ns[in_span], x_ns, g["t2m"].to_numpy())
            era_wind[in_span, j] = np.interp(grid_ns[in_span], x_ns, g["wind"].to_numpy())

    # Load 00 UTC D-1 IFS ensemble-mean forecasts for the months spanned by origins
    needed_ym = sorted(
        {(pd.Timestamp(o.target_day) - pd.Timedelta(days=1)).strftime("%Y-%m") for o in origins}
    )
    ifs_lookup: dict[tuple[str, pd.Timestamp], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    ifs_dir = interim_dir / "forecast_ifs_ens"
    for ym in needed_ym:
        p = ifs_dir / f"{ym}.parquet"
        if not p.exists():
            continue
        f = pd.read_parquet(p, columns=["site_code", "run_time", "valid_time", "t2m", "u10", "v10"])
        f = f[f["site_code"].isin(sites) & (f["run_time"].dt.hour == 0)].copy()
        if f.empty:
            continue
        f["t2m"] = f["t2m"] - 273.15
        f["wind"] = np.hypot(f["u10"], f["v10"])
        agg = (
            f.groupby(["site_code", "run_time", "valid_time"], observed=True)[["t2m", "wind"]]
            .mean()
            .reset_index()
        )
        for (sc, rt), blk in agg.groupby(["site_code", "run_time"], observed=True):
            blk = blk.sort_values("valid_time")
            v_ns = pd.DatetimeIndex(pd.to_datetime(blk["valid_time"], utc=True)).asi8
            ifs_lookup[
                (
                    sc,
                    pd.Timestamp(rt).tz_convert("UTC")
                    if pd.Timestamp(rt).tz
                    else pd.Timestamp(rt, tz="UTC"),
                )
            ] = (
                v_ns,
                blk["t2m"].to_numpy(dtype="float64"),
                blk["wind"].to_numpy(dtype="float64"),
            )

    local = index.tz_convert(LOCAL_TZ)
    tod = (local.hour * 2 + local.minute // 30).to_numpy(dtype="float32")
    dow = local.dayofweek.to_numpy(dtype="float32")
    ldate = local.tz_localize(None).normalize().to_numpy().astype("datetime64[D]")
    hol = _holiday_set(range(int(local.year.min()), int(local.year.max()) + 2))
    cal_covs = {
        "hod_sin": np.sin(2 * np.pi * tod / 48).astype("float32"),
        "hod_cos": np.cos(2 * np.pi * tod / 48).astype("float32"),
        "dow_sin": np.sin(2 * np.pi * dow / 7).astype("float32"),
        "dow_cos": np.cos(2 * np.pi * dow / 7).astype("float32"),
        "is_weekend": (dow >= 5).astype("float32"),
        "is_holiday": np.isin(ldate, list(hol)).astype("float32"),
    }

    # Precompute target-day 48 x nsites forecast weather and full lead+target slices per origin
    ifs_t2m_day, ifs_wind_day = {}, {}
    ifs_lead_slice = {}
    for o in origins:
        d = o.target_day
        stop = o.history_stop
        h_len = int(o.target_pos[-1] - stop + 1)
        fut_ns = grid_ns[stop : stop + h_len]
        steps = o.target_pos - stop
        run_day = pd.Timestamp(d) - pd.Timedelta(days=1)
        rt = pd.Timestamp(f"{run_day:%Y-%m-%d}T00:00:00", tz="UTC")
        t_mat = np.empty((h_len, n_s), dtype="float32")
        w_mat = np.empty((h_len, n_s), dtype="float32")
        for j, sc in enumerate(sites):
            entry = ifs_lookup.get((sc, rt))
            pt = era_t2m[max(0, stop - 48) : stop, j]
            pw = era_wind[max(0, stop - 48) : stop, j]
            t_fill = float(np.nanmean(pt)) if np.isfinite(pt).any() else 10.0
            w_fill = float(np.nanmean(pw)) if np.isfinite(pw).any() else 3.0
            if entry is not None and len(entry[0]) >= 2:
                t_mat[:, j] = _smooth_ifs_interp(fut_ns, entry[0], entry[1], fallback=t_fill)
                w_mat[:, j] = _smooth_ifs_interp(fut_ns, entry[0], entry[2], fallback=w_fill)
            else:
                t_mat[:, j] = t_fill
                w_mat[:, j] = w_fill
        ifs_lead_slice[d] = (t_mat, w_mat)
        ifs_t2m_day[d] = t_mat[steps]
        ifs_wind_day[d] = w_mat[steps]

    return {
        "era_t2m": era_t2m,
        "era_wind": era_wind,
        "ifs_t2m": ifs_t2m_day,
        "ifs_wind": ifs_wind_day,
        "ifs_lead_slice": ifs_lead_slice,
        "cal_covs": cal_covs,
        "holidays": hol,
    }


def run_chronos_covariates(
    observed_kw: pd.DataFrame,
    eligible: pd.DataFrame,
    output_dir: str | Path,
    *,
    windows: tuple[int, ...] = WEEKS,
    weather_bundle: dict | None = None,
    device: str | None = None,
    batch_size: int = 128,
    threads: int = 8,
) -> dict[int, pd.DataFrame]:
    """Covariate-aware Chronos-2 forecasts (Calendar + UK Bank Holidays + 00 UTC D-1 IFS weather)
    producing 7 quantiles [q10, q25, q50, q65, q70, q75, q90] with zero donor demand tuning."""
    import torch

    from .trust_transfer_data import transfer_origins

    index = observed_kw.index.tz_convert("UTC")
    eligible = eligible.sort_index()
    days = pd.DatetimeIndex(eligible.index)
    sites = eligible.columns
    values = observed_kw.loc[:, sites].to_numpy(dtype="float32")
    allowed = eligible.to_numpy(dtype=bool)
    sched = transfer_origins(index, str(days.min().date()), str(days.max().date()), 1)
    by_day = {o.target_day: o for o in sched}
    origins = [by_day[d] for d in eligible.index]
    positions = np.concatenate([o.target_pos for o in origins])
    target_index = index[positions]
    device = device or select_device()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if weather_bundle is None:
        weather_bundle = load_transfer_weather(observed_kw.loc[:, sites], origins)

    cal_covs = weather_bundle["cal_covs"]
    era_t2m = weather_bundle["era_t2m"]
    era_wind = weather_bundle["era_wind"]
    ifs_lead = weather_bundle["ifs_lead_slice"]
    columns = pd.MultiIndex.from_product([COV_QCOLS, sites], names=["quantile", "site_code"])
    pipe = None
    outputs = {}
    for weeks in windows:
        spec = {
            "protocol": 2,
            "variant": "cal_holiday_ifs_cubic",
            "model": CHRONOS2,
            "revision": REVISION,
            "chronos": version("chronos-forecasting"),
            "torch": version("torch"),
            "dtype": str(inference_dtype(device)),
            "backend": device.split(":")[0],
            "weeks": weeks,
            "quantiles": COV_QUANTILES,
            "input": _input_digest(values, sites, origins, allowed, weeks),
        }
        settings = json.dumps(spec, sort_keys=True).encode()
        path = output_dir / f"chronos2_ifs_{weeks}w.parquet"
        if path.exists():
            meta = pq.read_schema(path).metadata or {}
            if meta.get(METADATA) == settings:
                outputs[weeks] = pd.read_parquet(path)
                continue
        if pipe is None:
            pipe = _checkpoint(device, threads)
        storage = np.full((len(positions), len(COV_QUANTILES), len(sites)), np.nan, "float32")
        offset = 0
        with torch.inference_mode(), autocast(device):
            for origin, keep in zip(origins, allowed, strict=True):
                n = len(origin.target_pos)
                if keep.any():
                    start, stop = origin.history_start[weeks], origin.history_stop
                    steps = origin.target_pos - stop
                    h_len = int(steps[-1] + 1)
                    fut_slice = slice(stop, stop + h_len)
                    keep_idx = np.flatnonzero(keep)
                    t_fut, w_fut = ifs_lead[origin.target_day]
                    inputs = []
                    for j in keep_idx:
                        p_cov = {k: v[start:stop] for k, v in cal_covs.items()}
                        f_cov = {k: v[fut_slice] for k, v in cal_covs.items()}
                        # Strictly causal forward fill inside context [start, stop); constant fallback if leading NaNs
                        pt_raw = era_t2m[start:stop, j]
                        pw_raw = era_wind[start:stop, j]
                        t_first = (
                            float(pt_raw[np.isfinite(pt_raw)][0])
                            if np.isfinite(pt_raw).any()
                            else 10.0
                        )
                        w_first = (
                            float(pw_raw[np.isfinite(pw_raw)][0])
                            if np.isfinite(pw_raw).any()
                            else 3.0
                        )
                        pt = pd.Series(pt_raw).ffill().fillna(t_first).to_numpy(dtype="float32")
                        pw = pd.Series(pw_raw).ffill().fillna(w_first).to_numpy(dtype="float32")
                        p_cov["t2m"], p_cov["wind"] = pt, pw
                        f_cov["t2m"], f_cov["wind"] = t_fut[:, j], w_fut[:, j]
                        inputs.append(
                            {
                                "target": values[start:stop, j],
                                "past_covariates": p_cov,
                                "future_covariates": f_cov,
                            }
                        )
                    q_list, _ = pipe.predict_quantiles(
                        inputs,
                        prediction_length=h_len,
                        quantile_levels=COV_QUANTILES,
                        batch_size=batch_size,
                    )
                    q_arr = torch.stack([t[0] for t in q_list]).float().cpu().numpy()
                    selected = q_arr[:, steps]  # n_keep x n x n_q
                    storage[offset : offset + n][:, :, keep] = selected.transpose(1, 2, 0)
                offset += n
        wide = pd.DataFrame(
            storage.reshape(len(positions), -1), index=target_index, columns=columns
        )
        _cache_write(path, wide, settings)
        outputs[weeks] = wide
        logger.info("Stored %s (%d eligible site-days)", path, int(allowed.sum()))
    return outputs


def _invert_piecewise_quantiles(
    q_vals: np.ndarray, q_levels: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """Map uniform copula draws ``u`` (M x S x H) through marginal quantiles ``q_vals`` (S x H x K)."""
    q_sorted = np.sort(q_vals, axis=-1)
    lo_slope = np.maximum(q_sorted[..., 1] - q_sorted[..., 0], 1e-6) / (q_levels[1] - q_levels[0])
    hi_slope = np.maximum(q_sorted[..., -1] - q_sorted[..., -2], 1e-6) / (
        q_levels[-1] - q_levels[-2]
    )
    q0 = np.maximum(0.0, q_sorted[..., 0] - lo_slope * q_levels[0])
    q1 = q_sorted[..., -1] + hi_slope * (1.0 - q_levels[-1])
    knots = np.concatenate([q0[..., None], q_sorted, q1[..., None]], axis=-1)  # S x H x (K+2)
    tau_ext = np.r_[0.0, q_levels, 1.0]
    # Vectorised piecewise linear interpolation over tau_ext
    idx = np.clip(np.searchsorted(tau_ext, u, side="right") - 1, 0, len(tau_ext) - 2)
    t0 = tau_ext[idx]
    t1 = tau_ext[idx + 1]
    w = (u - t0) / np.maximum(t1 - t0, 1e-9)
    s_grid = np.arange(knots.shape[0])[None, :, None]
    h_grid = np.arange(knots.shape[1])[None, None, :]
    y0 = knots[s_grid, h_grid, idx]
    y1 = knots[s_grid, h_grid, idx + 1]
    return np.maximum(0.0, y0 + w * (y1 - y0))


def copula_trust_peaks(
    observed_kw: pd.DataFrame,
    quantile_wide: pd.DataFrame,
    trust_by_site: pd.Series,
    origins: list,
    eligible: pd.DataFrame,
    weeks: int,
    *,
    q_cols: list[str] = COV_QCOLS,
    q_levels: list[float] = COV_QUANTILES,
    method_name: str,
    n_min_scenarios: int = 48,
) -> pd.DataFrame:
    """Predict coincident trust peak size and slot via Schaake-shuffled empirical copula
    trajectories coupled from strictly pre-issue W-week local history (eliminating Jensen's
    underprediction bias of summing marginal medians)."""
    from scipy.stats import norm

    from ..config import LOCAL_TZ

    sites = trust_by_site.index
    trusts = pd.Index(trust_by_site.unique())
    members = {tr: np.flatnonzero((trust_by_site == tr).to_numpy()) for tr in trusts}
    values = observed_kw.loc[:, sites].to_numpy(dtype="float64")
    local = observed_kw.index.tz_convert(LOCAL_TZ)
    slot_all = (local.hour * 2 + local.minute // 30).to_numpy()
    day_all = local.tz_localize(None).normalize()
    q_tau = np.asarray(q_levels, dtype="float64")

    # Pre-extract 3D quantile array: T_eval x S x K
    q_stack = np.stack(
        [quantile_wide[c].loc[:, sites].to_numpy(dtype="float64") for c in q_cols], axis=-1
    )
    q_index = quantile_wide.index
    rows = []

    # Precompute AR(1) temporal Cholesky for fallback Gaussian copula scenarios (48 slots, rho_t=0.85)
    t_idx = np.arange(48)
    chol_t = np.linalg.cholesky(0.85 ** np.abs(t_idx[:, None] - t_idx[None, :]))

    for o in origins:
        d = o.target_day
        pos_q = q_index.get_indexer(observed_kw.index[o.target_pos])
        if (pos_q < 0).any():
            continue
        enabled = eligible.loc[d, sites].to_numpy(dtype=bool)
        start, stop = o.history_start[weeks], o.history_stop
        hist_vals = values[start:stop]
        hist_days = day_all[start:stop]
        hist_slots = slot_all[start:stop]
        # Gather complete standard 48-slot days wholly inside [start, stop)
        u_days = pd.unique(hist_days)
        day_slices = []
        for hd_i in u_days:
            m_d = np.flatnonzero(hist_days == hd_i)
            if len(m_d) == 48 and np.array_equal(hist_slots[m_d], np.arange(48)):
                day_slices.append(hist_vals[m_d])  # 48 x S
        hist_cube = np.stack(day_slices, axis=0) if day_slices else np.empty((0, 48, len(sites)))

        for tr in trusts:
            m_ids = members[tr]
            if not enabled[m_ids].all():
                continue
            q_sub = q_stack[pos_q][:, m_ids, :].transpose(1, 0, 2)  # |T| x 48 x K
            if not np.isfinite(q_sub).all():
                continue
            # Empirical Schaake rank templates from complete historical trust-days
            u_list = []
            if len(hist_cube):
                sub_cube = hist_cube[:, :, m_ids]  # D_h x 48 x |T|
                ok_d = np.isfinite(sub_cube).all(axis=(1, 2))
                good_cube = sub_cube[ok_d]
                if len(good_cube) >= 4:
                    # Empirical Weibull plotting positions (r / (M + 1)) per (site, slot)
                    ranks = np.argsort(np.argsort(good_cube, axis=0), axis=0) + 1.0
                    u_emp = (ranks / (len(good_cube) + 1.0)).transpose(0, 2, 1)  # M_emp x |T| x 48
                    u_list.append(u_emp)
            n_emp = sum(len(u) for u in u_list)
            if n_emp < n_min_scenarios:
                # Augment with cross-site equicorrelated (rho_s=0.5) + AR(1) temporal Gaussian copula
                n_extra = n_min_scenarios - n_emp
                seed_val = hash((str(d.date()), str(tr), int(weeks))) & 0xFFFFFFFF
                rng = np.random.default_rng(seed_val)
                n_m = len(m_ids)
                z_common = rng.standard_normal((n_extra, 1, 48)) @ chol_t.T
                z_idio = rng.standard_normal((n_extra, n_m, 48)) @ chol_t.T
                z_joint = np.sqrt(0.5) * z_common + np.sqrt(0.5) * z_idio
                u_list.append(norm.cdf(z_joint))
            u_all = np.concatenate(u_list, axis=0)  # M x |T| x 48
            scen = _invert_piecewise_quantiles(q_sub, q_tau, u_all)  # M x |T| x 48
            coincident = scen.sum(axis=1)  # M x 48
            peaks_m = coincident.max(axis=1)
            peak_kw = float(np.median(peaks_m))
            peak_slot = int(np.median(coincident, axis=0).argmax())
            peak_q10 = float(np.quantile(peaks_m, 0.10))
            peak_q90 = float(np.quantile(peaks_m, 0.90))
            peak_mean = float(np.mean(peaks_m))
            rows.append((tr, d, method_name, peak_kw, peak_slot, peak_q10, peak_q90, peak_mean))

    return pd.DataFrame(
        rows,
        columns=[
            "trust",
            "day",
            "method",
            "peak_kw",
            "peak_slot",
            "peak_q10",
            "peak_q90",
            "peak_mean",
        ],
    )


def donor_selected_dispatch(
    observed_kw: pd.DataFrame,
    quantile_wide: pd.DataFrame,
    trust_by_site: pd.Series,
    hardware_kw: pd.Series,
    cal_origins: list,
    test_origins: list,
    *,
    candidates: tuple[str, ...] = ("q50", "q65", "q70", "q75"),
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Select the battery-planning quantile level strictly on the 22 donor trusts during the
    Oct-Dec 2024 ``calibrate`` period, then assemble test-period dispatch trajectories per
    held-out trust with zero target-trust leakage."""
    from ..analysis import flexibility as fx

    sites = trust_by_site.index
    trusts = trust_by_site.to_numpy()
    power = hardware_kw.reindex(sites).to_numpy(dtype=float)
    cal_pos = np.concatenate([o.target_pos for o in cal_origins])
    test_pos = np.concatenate([o.target_pos for o in test_origins])
    cal_idx = observed_kw.index[cal_pos]
    test_idx = observed_kw.index[test_pos]

    y_cal = (
        observed_kw.loc[cal_idx, sites]
        .to_numpy(dtype=float)
        .reshape(len(cal_origins), 48, len(sites))
    )
    q_cal = {
        q: quantile_wide[q]
        .loc[cal_idx, sites]
        .to_numpy(dtype=float)
        .reshape(len(cal_origins), 48, len(sites))
        for q in candidates
        if q in quantile_wide.columns.get_level_values(0)
    }

    # Precompute realised cut per (cal_day, site) for each candidate quantile
    cuts_by_q = {}
    valid_ds = np.isfinite(y_cal).all(axis=1) & np.isfinite(power)[None, :] & (power[None, :] > 0)
    for q in q_cal:
        valid_ds &= np.isfinite(q_cal[q]).all(axis=1)
    d_idx, s_idx = np.where(valid_ds)
    y_flat = y_cal[d_idx, :, s_idx]
    p_flat = power[s_idx]
    e_flat = fx.DURATION_H * p_flat
    raw_pk = y_flat.max(axis=1)
    for q, arr in q_cal.items():
        th = fx.plan_threshold(np.maximum(arr[d_idx, :, s_idx], 0.0), p_flat, e_flat)
        cut = np.zeros((len(cal_origins), len(sites)), dtype=float)
        cut[d_idx, s_idx] = raw_pk - fx.realised_peak(th, y_flat, p_flat, e_flat)
        cuts_by_q[q] = cut

    chosen_by_trust: dict[str, str] = {}
    out = pd.DataFrame(np.nan, index=test_idx, columns=sites, dtype="float64")
    avail_q = list(q_cal.keys())
    for g in np.unique(trusts):
        donor = trusts != g
        scores = [cuts_by_q[q][:, donor].sum() for q in avail_q]
        best_q = avail_q[int(np.argmax(scores))]
        chosen_by_trust[str(g)] = best_q
        dst_cols = sites[trusts == g]
        out.loc[:, dst_cols] = quantile_wide[best_q].loc[test_idx, dst_cols]
    return out, chosen_by_trust
