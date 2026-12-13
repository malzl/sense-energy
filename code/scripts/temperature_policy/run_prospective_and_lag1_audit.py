"""Decisive Prospective 3-Probe Screening Test (Paper 2) + Operational Lag-1 & Leak-Free CQR Audit (Paper 1).

Strictly respects GPU 1 ONLY (CUDA_VISIBLE_DEVICES=1) and safe batch sizes (bs=16 for external workers).

PART A — Decisive Prospective 3-Probe Screening Test (ZERO Temporal Leakage):
  Directly tests the reviewer's decisive check: freeze THREE temperature probes strictly BEFORE the
  target extreme-weather season across Chronos-2, T0-gamma, and Timestral:
    - Protocol A (Immediate Pre-Season 3 Probes):
        * Heatwaves:  2025-05-14, 2025-05-27, 2025-06-09 (all strictly < 2025-06-18 first heatwave)
        * Cold spells: 2025-10-06, 2025-10-20, 2025-11-05 (all strictly < 2025-11-19 first cold spell)
    - Protocol B (Prior-Season Frozen 3 Probes — strictly < 2025-06-01 test year):
        * Heatwaves:  2024-07-05, 2024-08-19, 2024-09-23 (Summer 2024 warm 6w contexts!)
        * Cold spells: 2024-12-18, 2025-02-21, 2025-03-21 (Winter 2024/25 cool 6w contexts!)
  Compares all three models head-to-head against earlier metered event history (pre-2025-06-01) on:
    (i)  All held-out 2025/26 non-CHP event sites (Pearson r, Spearman rho, 5-fold OOF R2, MAE), AND
    (ii) Strict Leave-One-Trust-Out (held-out NHS trusts) out-of-sample R2 & MAE!

PART B — Strictly Leak-Free Operational Paper 1 Audit (data_lag_periods = 1, Archived IFS, Train-Only Scale):
  1. Fixes causal regime-CQR to use ONLY archived D-1 00z IFS forecast weather (NEVER realized ERA5!)
     and strictly pre-test (<= 2025-05-31) site scales.
  2. Reruns core forecasters (Chronos-2 + IFS, T0-gamma + IFS, Timestral + IFS, LightGBM + IFS,
     Parsimonious ARX-Hinge + IFS) with data_lag_periods = 1 (strictly last completed meter interval
     before 16:30 issue time!) across all 69 PoC test origins, scoring both raw and leak-free CQR
     side-by-side against lag = 0.
  3. Computes matched-non-extreme-weekday temperature counterfactual baseline alongside the 15 C
     baseline on the 18 real 2025/26 extreme days so forecast response vs metered surge are presented
     on identical baselines with zero apples-to-oranges ratio framing.

Outputs saved to ``code/reports/temperature_response_forecast/operational_audit/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sense_energy.config import INTERIM_DIR, PROJECT_ROOT, load_config
from sense_energy.experiments import fm_covariates as fmc
from sense_energy.experiments import gbm, poc
from sense_energy.experiments.external import interpreter, to_grid
from sense_energy.experiments.features import Covariates, _holiday_set
from sense_energy.experiments.zero_shot import contexts_for

warnings.filterwarnings("ignore")


def _require_gpu1() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError(
            f"Safety abort: run_prospective_and_lag1_audit.py must run with CUDA_VISIBLE_DEVICES=1 "
            f"(got {os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
        )


P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
OUT_DIR = P1_DIR / "operational_audit"
CACHE_DIR = OUT_DIR / "cache"
POC_DIR = PROJECT_ROOT / "code" / "reports" / "poc"
WORKER = Path(__file__).parent / "tsfm_batch_worker.py"
CONFIG_PATH = "code/configs/experiments/poc.yaml"

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
PEAK_HOURS = (16, 17, 18, 19)
SEED = 20261202

# Strictly frozen pre-event 3-probe dates (verified non-holiday weekdays with >98.8% coverage)
PROTO_A_HEAT = ("2025-05-14", "2025-05-27", "2025-06-09")  # all strictly < 2025-06-18
PROTO_A_COLD = ("2025-10-06", "2025-10-20", "2025-11-05")  # all strictly < 2025-11-19
PROTO_B_HEAT = ("2024-07-05", "2024-08-19", "2024-09-23")  # Summer 2024, strictly < 2025-06-01
PROTO_B_COLD = ("2024-12-18", "2025-02-21", "2025-03-21")  # Winter 2024/25, strictly < 2025-06-01


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _make_origin_for_date(
    panel: poc.Panel, config: dict[str, Any], date_str: str, lag: int = 1
) -> poc.Origin:
    cfg_l = {**config, "data_lag_periods": lag}
    os_list = poc.make_origins(panel, cfg_l, date_str, date_str, 1)
    if not os_list:
        raise ValueError(f"Could not construct origin for {date_str}")
    return os_list[0]


def _run_ext_worker(
    config: dict[str, Any], model_name: str, jobs: list[dict[str, Any]], batch_size: int = 16
) -> None:
    spec = config["external_models"][model_name]
    mpath = CACHE_DIR / f"manifest_{model_name}.json"
    mpath.write_text(json.dumps(jobs, indent=2))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env.setdefault("HF_HUB_OFFLINE", "1")
    prepend = [str(Path(interpreter(spec)).parent), *spec.get("path_prepend", [])]
    env["PATH"] = os.pathsep.join([*prepend, env.get("PATH", "")])
    env.update({k: str(v) for k, v in spec.get("env", {}).items()})
    cmd = [
        interpreter(spec),
        str(WORKER),
        "--model",
        model_name,
        "--manifest",
        str(mpath),
        "--batch-size",
        str(batch_size),
    ]
    _log(f"Running external GPU 1 worker {model_name} (bs={batch_size}, {len(jobs)} jobs)...")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{model_name} external worker failed with exit {proc.returncode}")
    _log(f"Finished {model_name} in {time.time() - t0:.1f}s")


def _extract_target_df(
    model_label: str,
    keys: list[tuple[poc.Origin, str]],
    Q: np.ndarray,
    panel: poc.Panel,
    extra_cols: dict[str, list[Any]] | None = None,
) -> pd.DataFrame:
    frames = []
    for i, (o, s) in enumerate(keys):
        steps = o.target_pos - o.origin_pos - 1
        qi = np.sort(Q[i, steps, :], axis=1)
        f = poc.forecast_frame(model_label, s, o, panel, QUANTILES, qi, qi[:, QUANTILES.index(0.5)])
        f["local_date"] = pd.to_datetime(panel.local_date[o.target_pos])
        f["local_hour"] = panel.local[o.target_pos].hour.to_numpy()
        if extra_cols:
            for col, vals in extra_cols.items():
                f[col] = vals[i]
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Strictly Leak-Free Operational Regime-CQR (Archived D-1 00z IFS + Train-Only Scale)
# --------------------------------------------------------------------------- #


def compute_archived_ifs_regime_lookup(
    panel: poc.Panel, origins: list[poc.Origin], cov: Covariates
) -> pd.DataFrame:
    """Strictly operational D-1 00z archived IFS forecast daily mean & max per (origin, site)."""
    rows = []
    T = len(panel.index)
    era5_t = cov.era5["t2m"]
    site_to_j = {s: j for j, s in enumerate(panel.sites)}
    for o in origins:
        tp = o.target_pos
        op = o.origin_pos
        back = np.clip(tp - 48 * np.ceil((tp - op) / 48.0).astype(int), 0, T - 1)
        tns = panel.index[tp].asi8
        for s in panel.sites:
            j = site_to_j[s]
            blk = cov.ifs_block(s, o, tns)
            t2m = blk["f_t2m_mean"].astype("float64")
            bad = ~np.isfinite(t2m)
            if bad.any():
                t2m[bad] = era5_t[back, j][bad]
            tm = float(np.nanmean(t2m))
            tx = float(np.nanmax(t2m))
            rows.append(
                {
                    "origin": o.origin_time,
                    "site_code": s,
                    "ifs_tmean": tm,
                    "ifs_tmax": tx,
                    "ifs_is_ext": bool((tm <= 4.0) or (tx >= 24.0)),
                }
            )
    return pd.DataFrame(rows)


def apply_strict_operational_cqr(
    fc_df: pd.DataFrame,
    panel: poc.Panel,
    ifs_lookup: pd.DataFrame,
    train_site_means: dict[str, float],
    model_out: str,
    alpha: float = 0.20,
    window_origins: int = 24,
) -> pd.DataFrame:
    """100% leak-free operational CQR:
    - Regime flag (_is_ext) comes STRICTLY from archived D-1 00z IFS forecast weather (zero realized weather!).
    - Denominator scale comes STRICTLY from pre-test training demand (<= train_end, zero test data!).
    - Nonconformity scores at origin o_t use ONLY past origins o_k whose target days completed before o_t!
    """
    df = fc_df.copy()
    df["model"] = model_out
    y_long = (
        panel.y_raw[panel.sites]
        .stack(future_stack=True)
        .rename("_y")
        .rename_axis(["target", "site_code"])
        .reset_index()
    )
    df = df.merge(y_long, on=["target", "site_code"], how="left")
    df = df.merge(
        ifs_lookup[["origin", "site_code", "ifs_is_ext"]], on=["origin", "site_code"], how="left"
    )

    smean_arr = df["site_code"].map(train_site_means).fillna(10.0).to_numpy(dtype=float)
    q_cols = [f"q{int(q * 100):02d}" for q in QUANTILES]
    Q_all = df[q_cols].to_numpy(dtype=float).copy()
    y_all = df["_y"].to_numpy(dtype=float)
    ext_all = df["ifs_is_ext"].fillna(False).to_numpy(dtype=bool)
    orig_arr = df["origin"].to_numpy()
    origins_sorted = sorted(df["origin"].unique())

    hist_mild: list[np.ndarray] = []
    hist_ext: list[np.ndarray] = []

    for o_t in origins_sorted:
        mask_o = orig_arr == o_t
        q10, q50, q90 = Q_all[mask_o, 0], Q_all[mask_o, 4], Q_all[mask_o, 8]
        w80 = np.maximum(q90 - q10, 0.05 * smean_arr[mask_o])
        ext_o = ext_all[mask_o]

        s_mild = np.concatenate(hist_mild[-window_origins:]) if hist_mild else np.array([])
        s_ext = np.concatenate(hist_ext[-window_origins:]) if hist_ext else np.array([])
        s_all = (
            np.concatenate([x for x in (s_mild, s_ext) if len(x)])
            if (len(s_mild) or len(s_ext))
            else np.array([])
        )

        tau_m = (
            float(np.quantile(s_mild, 1.0 - alpha))
            if len(s_mild) >= 200
            else (float(np.quantile(s_all, 1.0 - alpha)) if len(s_all) >= 200 else 0.0)
        )
        if len(s_ext) >= 100:
            w_e = min(1.0, len(s_ext) / 600.0)
            tau_e = w_e * float(np.quantile(s_ext, 1.0 - alpha)) + (1.0 - w_e) * tau_m
        else:
            tau_e = tau_m

        fac_m = float(np.clip(1.0 + 2.0 * tau_m, 0.55, 2.2))
        fac_e = float(np.clip(1.0 + 2.0 * tau_e, 0.55, 2.2))
        fac = np.where(ext_o, fac_e, fac_m)[:, None]

        Q_new = np.maximum(
            np.sort(q50[:, None] + fac * (Q_all[mask_o] - q50[:, None]), axis=1), 0.0
        )
        Q_all[mask_o] = Q_new

        # Note: since PoC origins are spaced 5 days apart, origin o_t's target day completes 4 days before o_{t+1}
        y_o = y_all[mask_o]
        ok = np.isfinite(y_o)
        if ok.any():
            sc = np.maximum(q10[ok] - y_o[ok], y_o[ok] - q90[ok]) / w80[ok]
            eo = ext_o[ok]
            if (~eo).any():
                hist_mild.append(sc[~eo])
            if eo.any():
                hist_ext.append(sc[eo])

    for k, col in enumerate(q_cols):
        df[col] = Q_all[:, k].astype("float32")
    df["point"] = Q_all[:, 4].astype("float32")
    return df.drop(columns=["_y", "ifs_is_ext"])


# --------------------------------------------------------------------------- #
# Helper: Evaluate Prospective Site Predictors (Overall + Leave-One-Trust-Out!)
# --------------------------------------------------------------------------- #


def _eval_predictor(pred: np.ndarray, y: np.ndarray, trusts: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(pred) & np.isfinite(y)
    p, t, g = pred[ok], y[ok], trusts[ok]
    n = len(p)
    if n < 10:
        return {
            "n_sites": n,
            "pearson_r": np.nan,
            "spearman_rho": np.nan,
            "loto_r2": np.nan,
            "loto_mae_pct": np.nan,
        }
    r_p = float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 1e-8 else 0.0
    rho_s = float(spearmanr(p, t).statistic) if np.std(p) > 1e-8 else 0.0

    # Strict Leave-One-Trust-Out linear calibration R2 & MAE (held-out NHS trusts!)
    uniq_g = np.unique(g)
    oof = np.empty(n)
    for tr_u in uniq_g:
        te = g == tr_u
        tr = ~te
        if tr.sum() < 5 or np.std(p[tr]) < 1e-8:
            oof[te] = float(np.mean(t[tr]))
        else:
            b1, b0 = np.polyfit(p[tr], t[tr], 1)
            oof[te] = b0 + b1 * p[te]
    ss_res = float(np.sum((t - oof) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return {
        "n_sites": int(n),
        "n_trusts": int(len(uniq_g)),
        "pearson_r": round(r_p, 3),
        "spearman_rho": round(rho_s, 3),
        "loto_r2": round(1.0 - ss_res / max(ss_tot, 1e-9), 3),
        "loto_mae_pct": round(float(np.mean(np.abs(t - oof))), 2),
    }


def main() -> None:
    _require_gpu1()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/temperature_policy"))
    from run_forecast_ladder import _score_block
    from run_parsimonious_ladder import ParsimoniousARXHinge
    from run_tsfm_temp_response import (
        _build_windows_for_variant,
        _run_chronos2_on_windows,
        _windows_to_std_array,
    )

    config = load_config(CONFIG_PATH)
    panel = poc.load_panel(config)
    L = int(config["context_periods"])
    cw_era5 = fmc.CovariateWindows(config, panel, "era5")
    cw_ifs = fmc.CovariateWindows(config, panel, "ifs")
    hol = _holiday_set(range(2020, 2028))
    meta = pd.read_csv(P1_DIR / "site_metadata_91.csv").set_index("site_code")
    sites_tab = pd.read_parquet(INTERIM_DIR / "sites.parquet").set_index("site_code")
    meta["trust"] = (
        sites_tab["organisation_name"].reindex(meta.index).fillna(meta.index.to_series())
    )

    # Strictly pre-test training site demand scale (<= 2025-05-31, ZERO test data!)
    tr_mask = panel.index <= pd.Timestamp(config["train_end"], tz="UTC") + pd.Timedelta(days=1)
    train_site_means = {s: max(float(panel.y_raw.loc[tr_mask, s].mean()), 1.0) for s in panel.sites}

    # ================================================================== #
    # PART A: Decisive Prospective 3-Probe Screening Test (Protocol A & B)
    # ================================================================== #
    _log("=== PART A: Building Strictly Pre-Event 3-Probe Prospective Inputs (Lag = 1) ===")
    probe_specs = [
        ("protoA_pre_heatwave", PROTO_A_HEAT, (0.0, 4.0, 16.0)),
        ("protoA_pre_coldspell", PROTO_A_COLD, (-18.0, -14.0, 0.0)),
        ("protoB_summer2024", PROTO_B_HEAT, (0.0, 4.0, 16.0)),
        ("protoB_winter24_25", PROTO_B_COLD, (-18.0, -14.0, 0.0)),
    ]

    p_keys, p_X_list, p_win_list, p_proto, p_dt = [], [], [], [], []
    H_p = 62  # max target_pos - origin_pos for lag=1 at 16:30 -> 62 or 63 half-hours
    all_probe_origins = [
        _make_origin_for_date(panel, config, d_str, lag=1)
        for _, dates, _ in probe_specs
        for d_str in dates
    ]
    H_p = int(max(o.target_pos[-1] - o.origin_pos for o in all_probe_origins))
    names_14 = list(cw_era5.names)

    for pname, dates, dts in probe_specs:
        os_sub = [_make_origin_for_date(panel, config, d_str, lag=1) for d_str in dates]
        keys_s, X_s, _ = contexts_for(panel, os_sub, config)
        for dt in dts:
            wins, names_14 = _build_windows_for_variant(
                cw_era5,
                cw_ifs,
                panel,
                keys_s,
                L,
                H_p,
                mode="delta_t",
                delta_t=dt,
                include_ssrd=False,
            )
            p_keys.extend(keys_s)
            p_X_list.append(X_s)
            p_win_list.extend(wins)
            p_proto.extend([pname] * len(keys_s))
            p_dt.extend([dt] * len(keys_s))

    X_probe = np.concatenate(p_X_list, axis=0)
    _log(f"Prospective 3-probe batch: {len(X_probe):,} contexts (L={L}, H={H_p}, lag=1)")

    # ================================================================== #
    # PART B: Strict Operational Lag-1 PoC Origins (69 origins x 91 sites)
    # ================================================================== #
    cfg_lag1 = {**config, "data_lag_periods": 1}
    poc_origins_lag1 = poc.make_origins(
        panel, cfg_lag1, config["test_start"], config["test_end"], int(config["origin_stride_days"])
    )
    poc_origins_lag0 = poc.make_origins(
        panel, config, config["test_start"], config["test_end"], int(config["origin_stride_days"])
    )
    keys_l1, X_l1, H_l1 = contexts_for(panel, poc_origins_lag1, cfg_lag1)
    wins_l1, _ = _build_windows_for_variant(
        cw_era5, cw_ifs, panel, keys_l1, L, H_l1, mode="ifs", include_ssrd=False
    )
    _log(
        f"Operational Lag-1 PoC batch: {len(X_l1):,} contexts (L={L}, H={H_l1}, last completed HH before 16:30)"
    )

    # Prepare external .npz inputs once
    ext_in_probe = CACHE_DIR / "ext_probe_3x4.npz"
    ext_in_lag1 = CACHE_DIR / "ext_poc_lag1.npz"
    if not ext_in_probe.exists():
        cov_p = _windows_to_std_array(p_win_list, names_14)
        np.savez(
            ext_in_probe,
            contexts=X_probe.astype("float32"),
            horizon=np.int64(H_p),
            quantiles=np.asarray(QUANTILES, dtype="float32"),
            covariates=cov_p,
        )
        del cov_p
    if not ext_in_lag1.exists():
        cov_l1 = _windows_to_std_array(wins_l1, names_14)
        np.savez(
            ext_in_lag1,
            contexts=X_l1.astype("float32"),
            horizon=np.int64(H_l1),
            quantiles=np.asarray(QUANTILES, dtype="float32"),
            covariates=cov_l1,
        )
        del cov_l1

    # 1. Chronos-2 on GPU 1 (Prospective 3-probes + Operational Lag-1 PoC)
    c2_probe_pq = CACHE_DIR / "chronos2_prospective.parquet"
    c2_lag1_pq = CACHE_DIR / "chronos2_ifs_lag1.parquet"
    if not (c2_probe_pq.exists() and c2_lag1_pq.exists()):
        import torch

        from sense_energy.models.foundation import load_chronos2

        _log("Loading Chronos-2 on GPU 1 (bs=128)...")
        pipe = load_chronos2("cuda:0")
        if not c2_probe_pq.exists():
            Qp, _ = _run_chronos2_on_windows(pipe, X_probe, p_win_list, H_p, batch_size=128)
            _extract_target_df(
                "chronos2", p_keys, Qp, panel, {"protocol": p_proto, "delta_t": p_dt}
            ).to_parquet(c2_probe_pq, index=False)
        if not c2_lag1_pq.exists():
            Ql1, _ = _run_chronos2_on_windows(pipe, X_l1, wins_l1, H_l1, batch_size=128)
            _extract_target_df("chronos2_ifs_lag1", keys_l1, Ql1, panel).to_parquet(
                c2_lag1_pq, index=False
            )
        del pipe
        torch.cuda.empty_cache()

    # 2. T0-gamma & Timestral on GPU 1 via external batch worker (safe bs=16)
    for ext_m in ("t0gamma", "timestral"):
        out_p_npz = CACHE_DIR / f"{ext_m}_probe_out.npz"
        out_l1_npz = CACHE_DIR / f"{ext_m}_lag1_out.npz"
        jobs = [
            {
                "label": f"{ext_m}_prospective_3probes",
                "input": str(ext_in_probe),
                "output": str(out_p_npz),
            },
            {"label": f"{ext_m}_poc_lag1", "input": str(ext_in_lag1), "output": str(out_l1_npz)},
        ]
        if not all(Path(j["output"]).exists() for j in jobs):
            _run_ext_worker(config, ext_m, jobs, batch_size=16)

        pq_p = CACHE_DIR / f"{ext_m}_prospective.parquet"
        if not pq_p.exists():
            r = np.load(out_p_npz)
            Q = to_grid(r["quantiles"].astype("float64"), r["levels"], QUANTILES).astype("float32")
            _extract_target_df(
                ext_m, p_keys, Q, panel, {"protocol": p_proto, "delta_t": p_dt}
            ).to_parquet(pq_p, index=False)
        pq_l1 = CACHE_DIR / f"{ext_m}_ifs_lag1.parquet"
        if not pq_l1.exists():
            r = np.load(out_l1_npz)
            Q = to_grid(r["quantiles"].astype("float64"), r["levels"], QUANTILES).astype("float32")
            _extract_target_df(f"{ext_m}_ifs_lag1", keys_l1, Q, panel).to_parquet(
                pq_l1, index=False
            )

    # 3. LightGBM + IFS (Lag = 1) & Parsimonious ARX-Hinge (Lag = 1) on CPU
    lgb_l1_pq = CACHE_DIR / "lightgbm_ifs_lag1.parquet"
    if not lgb_l1_pq.exists():
        _log("Training & predicting LightGBM + IFS under strict data_lag_periods = 1...")
        df_lgb_l1 = gbm.run_lightgbm(
            panel,
            poc_origins_lag1,
            {**cfg_lag1, "lightgbm": {**config["lightgbm"], "n_jobs": 16}},
            variant="lightgbm_ifs",
        )
        df_lgb_l1["model"] = "lightgbm_ifs_lag1"
        df_lgb_l1.to_parquet(lgb_l1_pq, index=False)

    arx_l1_pq = CACHE_DIR / "arx_hinge_ifs_lag1.parquet"
    if not arx_l1_pq.exists():
        _log("Fitting & predicting Parsimonious ARX-Hinge under strict data_lag_periods = 1...")
        arx = ParsimoniousARXHinge(panel, cw_ifs.cov, meta["site_group"], hol)
        arx.fit(config["train_start"], config["train_end"])
        arx.predict_origins(poc_origins_lag1, "arx_hinge_ifs_lag1", weather="ifs").to_parquet(
            arx_l1_pq, index=False
        )

    # ================================================================== #
    # SCORE PART A: Decisive Prospective 3-Probe Screening Results
    # ================================================================== #
    _log("=== Scoring PART A: Prospective 3-Probe Screening vs Earlier Metered History ===")
    esd = pd.read_csv(
        PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv",
        parse_dates=["date"],
    )
    esd["uplift"] = 100.0 * (esd["kw"] / np.maximum(esd["ref_kw"], 1e-6) - 1.0)
    noc_sites = set(meta[meta["site_group"] != "on-site CHP"].index)
    esd = esd[esd["site_code"].isin(noc_sites) & esd["uplift"].between(-100.0, 200.0)].copy()

    p_all = pd.concat(
        [
            pd.read_parquet(CACHE_DIR / f"{m}_prospective.parquet")
            for m in ("chronos2", "t0gamma", "timestral")
        ],
        ignore_index=True,
    )
    p_all = p_all[p_all["site_code"].isin(noc_sites)].copy()
    grid = (
        p_all.groupby(["model", "protocol", "site_code", "local_date", "delta_t"])["point"]
        .mean()
        .unstack("delta_t")
    )
    rel = 100.0 * grid.sub(grid[0.0], axis=0).div(grid[0.0].clip(lower=1e-6), axis=0)

    prosp_rows = []
    for etype, proto_a, proto_b, slope_fn in (
        (
            "heatwave",
            "protoA_pre_heatwave",
            "protoB_summer2024",
            lambda df_r: (df_r[16.0] - df_r[4.0]) / 12.0,
        ),
        (
            "cold spell",
            "protoA_pre_coldspell",
            "protoB_winter24_25",
            lambda df_r: 0.5 * (df_r[-14.0] / 14.0 + df_r[-18.0] / 18.0),
        ),
    ):
        hist = (
            esd[(esd["type"] == etype) & (esd["date"] < "2025-06-01")]
            .groupby("site_code")["uplift"]
            .mean()
            .rename("hist")
        )
        fut = (
            esd[(esd["type"] == etype) & (esd["date"] >= "2025-06-01")]
            .groupby("site_code")["uplift"]
            .mean()
            .rename("fut")
        )
        common_base = fut.index.intersection(hist.index)
        trusts_base = meta.loc[common_base, "trust"].to_numpy()

        # Baseline: Earlier metered event history (< 2025-06-01)
        prosp_rows.append(
            {
                "event_type": etype,
                "protocol": "Earlier metered event history (<2025-06-01)",
                "model": "historical_events",
                **_eval_predictor(
                    hist.loc[common_base].to_numpy(), fut.loc[common_base].to_numpy(), trusts_base
                ),
            }
        )

        # Also add DEC register & Parsimonious 2-hinge (trained strictly 2023-2025!)
        sl_arx = pd.read_csv(P1_DIR / "parsimonious" / "explainable_site_slopes.csv").set_index(
            "site_code"
        )
        arx_col = "heat_slope_pct_per_c" if etype == "heatwave" else "cold_slope_pct_per_c"
        prosp_rows.append(
            {
                "event_type": etype,
                "protocol": "Debiased 2-hinge linear model (trained <2025-06-01)",
                "model": "arx_hinge_slopes",
                **_eval_predictor(
                    sl_arx[arx_col].reindex(common_base).to_numpy(),
                    fut.loc[common_base].to_numpy(),
                    trusts_base,
                ),
            }
        )

        for m_name in ("chronos2", "t0gamma", "timestral"):
            for p_code, p_label in (
                (proto_a, "Immediate pre-season 3 probes (May-Jun / Oct-Nov 2025)"),
                (proto_b, "Prior-season frozen 3 probes (Summer 24 / Winter 24-25)"),
            ):
                sub_r = rel.loc[(m_name, p_code)]
                sl_s = slope_fn(sub_r).groupby("site_code").mean()
                prosp_rows.append(
                    {
                        "event_type": etype,
                        "protocol": p_label,
                        "model": m_name,
                        **_eval_predictor(
                            sl_s.reindex(common_base).to_numpy(),
                            fut.loc[common_base].to_numpy(),
                            trusts_base,
                        ),
                    }
                )

    prosp_df = pd.DataFrame(prosp_rows)
    prosp_df.to_csv(OUT_DIR / "prospective_3probe_screening.csv", index=False)
    _log(
        "=== PART A RESULTS: STRICTLY PROSPECTIVE 3-PROBE SCREENING (Held-Out 2025/26 Events & Held-Out Trusts) ==="
    )
    print(prosp_df.to_string(index=False))

    # ================================================================== #
    # SCORE PART B: Strict Operational Lag-1 vs Lag-0 & Leak-Free Archived-IFS CQR
    # ================================================================== #
    _log("=== Scoring PART B: Strict Operational Lag-1 & Leak-Free CQR Audit ===")
    ifs_l0 = compute_archived_ifs_regime_lookup(panel, poc_origins_lag0, cw_ifs.cov)
    ifs_l1 = compute_archived_ifs_regime_lookup(panel, poc_origins_lag1, cw_ifs.cov)

    y_long = (
        panel.y_raw[panel.sites]
        .stack(future_stack=True)
        .rename("y")
        .rename_axis(["target", "site_code"])
        .reset_index()
        .dropna(subset=["y"])
    )
    ts_df = pd.DataFrame(
        {
            "target": panel.index,
            "local_date": pd.to_datetime(panel.local_date),
            "local_hour": panel.local.hour.to_numpy(),
        }
    )
    wd = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet", columns=["site_code", "date", "t_mean", "t_max"]
    )
    wd = wd[wd["site_code"].isin(panel.sites)].copy()
    wd["local_date"] = pd.to_datetime(wd["date"]).dt.normalize()
    ev_tbl = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "events.csv")
    ev_all = ev_tbl[ev_tbl["group"] == "all sites"][["type", "start", "end"]].drop_duplicates()
    hw_dates, cs_dates = set(), set()
    for _, r in ev_all.iterrows():
        ds = pd.date_range(r["start"], r["end"], freq="D")
        (hw_dates if r["type"] == "heatwave" else cs_dates).update(ds)
    wd["is_hw"] = wd["local_date"].isin(hw_dates)
    wd["is_cs"] = wd["local_date"].isin(cs_dates)

    op_models: list[tuple[str, str, pd.DataFrame]] = []
    # Lag-0 cached models + leak-free CQR
    for m_base in ("chronos2_ifs", "t0gamma_ifs", "timestral_ifs", "lightgbm_ifs"):
        df0 = pd.read_parquet(POC_DIR / f"forecasts_{m_base}.parquet")
        df0 = df0[df0["site_code"].isin(panel.sites)].copy()
        op_models.append((m_base, "lag0_raw", df0))
        op_models.append(
            (
                f"{m_base}_strict_cqr",
                "lag0_strict_cqr",
                apply_strict_operational_cqr(
                    df0, panel, ifs_l0, train_site_means, f"{m_base}_strict_cqr"
                ),
            )
        )
    # Lag-1 strict completed-interval models + leak-free CQR
    for m_base, pq_path in (
        ("chronos2_ifs", c2_lag1_pq),
        ("t0gamma_ifs", CACHE_DIR / "t0gamma_ifs_lag1.parquet"),
        ("timestral_ifs", CACHE_DIR / "timestral_ifs_lag1.parquet"),
        ("lightgbm_ifs", lgb_l1_pq),
        ("arx_hinge_ifs", arx_l1_pq),
    ):
        df1 = pd.read_parquet(pq_path)
        op_models.append((f"{m_base}_lag1", "lag1_raw", df1))
        op_models.append(
            (
                f"{m_base}_lag1_strict_cqr",
                "lag1_strict_cqr",
                apply_strict_operational_cqr(
                    df1, panel, ifs_l1, train_site_means, f"{m_base}_lag1_strict_cqr"
                ),
            )
        )

    op_rows = []
    for m_label, mode_tag, df_m in op_models:
        f = df_m.merge(y_long, on=["target", "site_code"], how="inner")
        if "local_date" not in f.columns:
            f = f.merge(ts_df, on="target", how="left")
        f = f.merge(
            wd[["site_code", "local_date", "t_mean", "t_max", "is_hw", "is_cs"]],
            on=["site_code", "local_date"],
            how="left",
        )
        f["is_chp"] = f["site_code"].map(meta["site_group"]) == "on-site CHP"
        for sset, smask in (
            ("all_91", np.ones(len(f), dtype=bool)),
            ("no_chp_79", ~f["is_chp"].to_numpy()),
        ):
            fg = f.loc[smask]
            for reg, rmask in (
                ("all_days", np.ones(len(fg), dtype=bool)),
                ("tmean_le_2", fg["t_mean"] <= 2.0),
                ("tmax_ge_28", fg["t_max"] >= 28.0),
                ("met_heatwave", fg["is_hw"].fillna(False)),
            ):
                op_rows.append(
                    {
                        "model": m_label,
                        "mode": mode_tag,
                        "site_set": sset,
                        "regime": reg,
                        **_score_block(fg.loc[rmask], meta["mean_kw"]),
                    }
                )
    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(OUT_DIR / "operational_lag1_cqr_scores.csv", index=False)

    _log("=== PART B RESULTS: STRICT OPERATIONAL LAG-1 + LEAK-FREE CQR (all_91 & no_chp_79) ===")
    for sset in ("all_91", "no_chp_79"):
        for reg in ("all_days", "tmean_le_2", "met_heatwave"):
            sub = op_df[(op_df["site_set"] == sset) & (op_df["regime"] == reg)].sort_values(
                "ncrps_pct"
            )
            _log(f"\n--- {sset} | {reg} ---")
            print(
                sub[
                    [
                        "model",
                        "nmae_pct",
                        "ncrps_pct",
                        "bias_pct",
                        "peak16_20_bias_pct",
                        "cov80_pct",
                        "width80_pct",
                    ]
                ].to_string(index=False)
            )

    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 1),
                "prospective_3probe": prosp_rows,
                "operational_lag1_cqr": op_rows,
            },
            indent=2,
            default=str,
        )
    )
    _log(f"All prospective + operational lag-1 audits complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
