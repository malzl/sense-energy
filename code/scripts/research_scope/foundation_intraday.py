"""Repeat the two-hour residual and direct meter updates on the original every-third-day grid."""

import sys

import numpy as np
import pandas as pd
from fm_worker import load_new_model, run_new_model

from sense_energy.analysis import forecast_extensions as scoring
from sense_energy.config import REPORTS_DIR
from sense_energy.experiments import forecast_extensions as ext


def run(family, weather):
    cfg, panel = ext.setup()
    out = REPORTS_DIR / "foundation_comparison"
    name = f"{family}_{weather}"
    path = (
        REPORTS_DIR / "forecast_anatomy/forecasts_record_ifs.parquet"
        if weather == "chronos_ifs"
        else out / f"record_{name}.parquet"
    )
    day = pd.read_parquet(path, columns=["target", "site_code", "point"])
    ahead = (
        day.pivot(index="target", columns="site_code", values="point")
        .reindex(index=panel.index, columns=panel.sites)
        .to_numpy("float32")
    )
    raw = panel.y_raw[panel.sites].to_numpy("float32")
    filled = panel.y_imp[panel.sites].to_numpy("float32")
    residual = filled - ahead
    first = pd.Timestamp(ext.RECORD_START) + pd.Timedelta(days=ext.RESID_CONTEXT // 48)
    days = pd.date_range(first, ext.RECORD_END, freq=f"{ext.RESID_STRIDE}D").to_numpy(
        dtype="datetime64[D]"
    )
    starts = ext.block_starts(panel.tod, panel.local_date, days)
    L = cfg["context_periods"]
    starts = starts[starts >= L]
    h = ext.RESID_HORIZON
    fixed = out / f"intraday_{family}_chronos_ifs.parquet"
    direct = None
    if weather != "chronos_ifs" and fixed.exists():
        direct = (
            pd.read_parquet(fixed, columns=["target", "site_code", "direct"])
            .pivot(index="target", columns="site_code", values="direct")
            .reindex(index=panel.index, columns=panel.sites)
            .to_numpy("float32")
        )
    frames = []
    model = load_new_model(family)
    for i in range(0, len(starts), 180):
        ps = starts[i : i + 180]
        xr = ext.windows_before(residual, ps, ext.RESID_CONTEXT)
        base = ext.windows_from(ahead, ps, h)
        ok = (np.isfinite(xr).mean(axis=1) >= ext.MIN_FINITE) & np.isfinite(base).all(axis=1)
        if not ok.any():
            continue
        last = np.nan_to_num(xr[ok, -1])
        xr = ext.fill_rows(xr[ok].copy())
        xd = ext.fill_rows(ext.windows_before(filled, ps, L)[ok].copy())
        residual_q, _ = run_new_model(family, xr, h, None, 128, [0.5], model)
        if direct is None:
            direct_q, _ = run_new_model(family, xd, h, None, 128, [0.5], model)
            meter_pred = direct_q[:, :, 0]
        else:
            meter_pred = ext.windows_from(direct, ps, h)[ok]
            if not np.isfinite(meter_pred).all():
                raise ValueError("Cached direct forecasts do not cover these meter windows")
        base = base[ok]
        pos = np.repeat(ps, len(panel.sites))[ok, None] + np.arange(h)
        ids = np.tile(panel.sites, len(ps))[ok]
        frames.append(
            pd.DataFrame(
                {
                    "site_code": np.repeat(ids, h),
                    "target": panel.index[pos.ravel()],
                    "step": np.tile(np.arange(1, h + 1), len(ids)),
                    "y": ext.windows_from(raw, ps, h)[ok].ravel(),
                    "day_ahead": base.ravel(),
                    "direct": meter_pred.ravel(),
                    "corrected": (base + residual_q[:, :, 0]).ravel(),
                    "error_carried": (base + last[:, None]).ravel(),
                    "value_carried": np.repeat(xd[:, -1], h),
                }
            )
        )
    path = out / f"intraday_{name}.parquet"
    wide = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["site_code", "target"], keep="last"
    )
    temp = path.with_suffix(".partial")
    wide.to_parquet(temp, index=False)
    temp.replace(path)
    for label, table in scoring.correction(panel, cfg, path).items():
        table.to_csv(out / f"{label}_{name}.csv", index=False)


if __name__ == "__main__":
    run(*sys.argv[1:])
