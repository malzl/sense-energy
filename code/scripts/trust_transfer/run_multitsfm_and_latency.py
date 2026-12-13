"""Track 1 replication: covariate-conditioned T0-gamma & Timestral cold-start transfer
(with Donor CQR, Schaake-copula peaks, donor-selected quantile dispatch, and MCS) plus
Chronos-2 / Chronos-2+IFS meter-delivery latency sweep (0h, 2h, 12h, 24h, 48h).

Usage:
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python code/scripts/trust_transfer/run_multitsfm_and_latency.py --stage all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from sense_energy.analysis import flexibility as fx
from sense_energy.analysis.trust_transfer import (
    model_confidence_set,
    score_transfer,
    summarise_transfer,
    weighted_peak_sensitivity,
)
from sense_energy.config import LOCAL_TZ, PROJECT_ROOT, REPORTS_DIR, load_config
from sense_energy.experiments import poc
from sense_energy.experiments.external import WORKER, interpreter
from sense_energy.experiments.features import _holiday_set
from sense_energy.experiments.forecast_probe import setup as poc_setup
from sense_energy.experiments.trust_transfer import OUTPUT as TT_OUT
from sense_energy.experiments.trust_transfer import (
    case_eligibility,
    load_transfer_panel,
    schedule,
)
from sense_energy.experiments.trust_transfer_data import WINDOWS
from sense_energy.experiments.trust_transfer_models import (
    COV_QCOLS,
    COV_QUANTILES,
    _checkpoint,
    copula_trust_peaks,
    donor_selected_dispatch,
    load_transfer_weather,
)
from sense_energy.experiments.trust_transfer_pooled import (
    conditional_interval_diagnostics,
    cqr_interval_score,
    interval_score,
)

FC_OUT = REPORTS_DIR / "foundation_comparison"
EXT_MODELS = ("t0gamma", "timestral")
COV_KEYS = ("hod_sin", "hod_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday")


def _build_ext_covariate_tensors(
    kw: pd.DataFrame,
    origins: list,
    allowed: np.ndarray,
    weeks: int,
    weather_bundle: dict,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], int]:
    """Assemble (N, L) contexts and (N, F, L + H) covariates for T0-gamma / Timestral."""
    values = kw.to_numpy(dtype="float32")
    cal_covs = weather_bundle["cal_covs"]
    era_t2m = weather_bundle["era_t2m"]
    era_wind = weather_bundle["era_wind"]
    ifs_lead = weather_bundle["ifs_lead_slice"]

    width = max(o.history_stop - o.history_start[weeks] for o in origins)
    lead = max(int(o.target_pos[-1] - o.history_stop + 1) for o in origins)
    n_feat = len(COV_KEYS) + 2  # 6 calendar + t2m + wind

    ctx_blocks, cov_blocks, coords = [], [], []
    for o, mask in zip(origins, allowed, strict=True):
        if not mask.any():
            coords.append((np.empty(0, dtype=int), o.target_pos - o.history_stop))
            continue
        start, stop = o.history_start[weeks], o.history_stop
        steps = o.target_pos - stop
        h_len = int(steps[-1] + 1)
        pad_left = width - (stop - start)
        pad_right = lead - h_len
        keep_idx = np.flatnonzero(mask)
        t_fut, w_fut = ifs_lead[o.target_day]

        b_ctx = np.full((len(keep_idx), width), np.nan, dtype="float32")
        b_cov = np.zeros((len(keep_idx), n_feat, width + lead), dtype="float32")

        # Shared calendar covariates across sites for this origin
        full_slice = slice(start, stop + h_len)
        for f_i, k in enumerate(COV_KEYS):
            arr = cal_covs[k][full_slice]
            b_cov[:, f_i, pad_left : pad_left + len(arr)] = arr[None, :]
            if pad_left > 0:
                b_cov[:, f_i, :pad_left] = arr[0]
            if pad_right > 0:
                b_cov[:, f_i, pad_left + len(arr) :] = arr[-1]

        for loc_i, j in enumerate(keep_idx):
            b_ctx[loc_i, pad_left:] = values[start:stop, j]
            pt_raw = era_t2m[start:stop, j]
            pw_raw = era_wind[start:stop, j]
            t0 = float(pt_raw[np.isfinite(pt_raw)][0]) if np.isfinite(pt_raw).any() else 10.0
            w0 = float(pw_raw[np.isfinite(pw_raw)][0]) if np.isfinite(pw_raw).any() else 3.0
            pt = pd.Series(pt_raw).ffill().fillna(t0).to_numpy(dtype="float32")
            pw = pd.Series(pw_raw).ffill().fillna(w0).to_numpy(dtype="float32")
            t_all = np.concatenate([pt, t_fut[:h_len, j]])
            w_all = np.concatenate([pw, w_fut[:h_len, j]])
            b_cov[loc_i, -2, pad_left : pad_left + len(t_all)] = t_all
            b_cov[loc_i, -1, pad_left : pad_left + len(w_all)] = w_all
            if pad_left > 0:
                b_cov[loc_i, -2, :pad_left] = t_all[0]
                b_cov[loc_i, -1, :pad_left] = w_all[0]
            if pad_right > 0:
                b_cov[loc_i, -2, pad_left + len(t_all) :] = t_all[-1]
                b_cov[loc_i, -1, pad_left + len(w_all) :] = w_all[-1]

        ctx_blocks.append(b_ctx)
        cov_blocks.append(b_cov)
        coords.append((keep_idx, steps))

    return np.concatenate(ctx_blocks), np.concatenate(cov_blocks), coords, lead


def run_multitsfm_covariates() -> dict:
    """Run T0-gamma + IFS and Timestral + IFS across 2w/6w/12w and score all 6 TSFM arms
    with Donor CQR, Schaake copula peaks, donor-selected quantile dispatch, and MCS."""
    config = load_config("code/configs/experiments/poc.yaml")
    panel = load_transfer_panel()
    kw = panel.actual * 2.0
    sites = list(kw.columns)
    sched = schedule(panel)
    origins = sched["calibrate"] + sched["test"]
    cal_idx = kw.index[np.concatenate([o.target_pos for o in sched["calibrate"]])]
    test_idx = kw.index[np.concatenate([o.target_pos for o in sched["test"]])]
    full_idx = kw.index[np.concatenate([o.target_pos for o in origins])]
    first = sched["test"][0]
    power = 0.2 * kw.iloc[first.history_start[2] : first.history_stop].mean()
    trust = panel.cohort.loc[sites, "trust_id"]
    FC_OUT.mkdir(parents=True, exist_ok=True)

    weather_bundle = load_transfer_weather(kw, origins)

    for weeks in WINDOWS:
        allowed = case_eligibility(panel, origins, (weeks,)).to_numpy(dtype=bool)
        need = [m for m in EXT_MODELS if not (FC_OUT / f"{m}_ifs_{weeks}w.parquet").exists()]
        if need:
            ctx, cov, coords, lead = _build_ext_covariate_tensors(
                kw, origins, allowed, weeks, weather_bundle
            )
            with TemporaryDirectory() as tmp:
                tp = Path(tmp)
                np.savez(
                    tp / "tasks.npz",
                    contexts=ctx,
                    covariates=cov,
                    horizon=lead,
                    quantiles=np.asarray(COV_QUANTILES, dtype="float32"),
                )
                for model in need:
                    t0 = time.time()
                    bs = 16 if weeks == 12 else 32
                    subprocess.run(
                        [
                            interpreter(config["external_models"][model]),
                            str(WORKER),
                            "--model",
                            model,
                            "--input",
                            str(tp / "tasks.npz"),
                            "--output",
                            str(tp / "out.npz"),
                            "--batch-size",
                            str(bs),
                        ],
                        check=True,
                        env={**os.environ, "HF_HUB_OFFLINE": "1"},
                    )
                    q = np.load(tp / "out.npz")["quantiles"]
                    arr = np.full(
                        (len(full_idx), len(COV_QUANTILES), len(sites)), np.nan, dtype="float32"
                    )
                    pos = 0
                    for i, (ids, steps) in enumerate(coords):
                        if len(ids):
                            # q slice: n_ids x lead x K -> take steps -> (48, K, n_ids)
                            arr[i * 48 : (i + 1) * 48][:, :, ids] = q[pos : pos + len(ids)][
                                :, steps
                            ].transpose(1, 2, 0)
                            pos += len(ids)
                    assert pos == len(q)
                    cols_mi = pd.MultiIndex.from_product(
                        [COV_QCOLS, sites], names=["quantile", "site_code"]
                    )
                    cache = FC_OUT / f"{model}_ifs_{weeks}w.parquet"
                    tmp_p = cache.with_suffix(".partial")
                    pd.DataFrame(
                        arr.reshape(len(full_idx), -1), index=full_idx, columns=cols_mi
                    ).to_parquet(tmp_p)
                    tmp_p.replace(cache)
                    print(f"Saved {cache.name} ({time.time() - t0:.1f}s)", flush=True)

    # Assemble unified multi-TSFM scoring (requires trust_transfer chronos2_ifs parquets if present)
    predictions: dict[str, pd.DataFrame] = {}
    dispatch_fc: dict[str, pd.DataFrame] = {}
    copula_frames: list[pd.DataFrame] = []
    cond_diag: dict[str, dict] = {}
    donor_q_sel: dict[str, dict[str, str]] = {}

    # Compute local W-week context mean scales directly from raw kw for exact alignment
    def _ctx_scale(w: int) -> pd.DataFrame:
        vals = kw.to_numpy(dtype=float)
        mat = np.full((len(full_idx), len(sites)), np.nan, dtype=float)
        for i, o in enumerate(origins):
            s, e = o.history_start[w], o.history_stop
            with np.errstate(all="ignore"):
                mu = np.nanmean(vals[s:e], axis=0)
            mat[i * 48 : (i + 1) * 48] = mu[None, :]
        return pd.DataFrame(mat, index=full_idx, columns=sites)

    def _to_q_first(df: pd.DataFrame) -> pd.DataFrame:
        if df.columns.nlevels == 2 and "q50" in df.columns.get_level_values(1):
            sw = df.swaplevel(0, 1, axis=1).sort_index(axis=1)
            sw.columns.names = ["quantile", "site_code"]
            return sw
        return df

    for w in WINDOWS:
        scale_w = _ctx_scale(w)
        native_elig = case_eligibility(panel, sched["test"], (w,))
        arm_specs: list[tuple[str, Path, bool]] = [
            (f"chronos_{w}w", TT_OUT / f"chronos2_{w}w.parquet", False),
            (f"chronos_ifs_{w}w", TT_OUT / f"chronos2_ifs_{w}w.parquet", True),
            (f"t0gamma_{w}w", FC_OUT / f"t0gamma_{w}w.parquet", False),
            (f"t0gamma_ifs_{w}w", FC_OUT / f"t0gamma_ifs_{w}w.parquet", True),
            (f"timestral_{w}w", FC_OUT / f"timestral_{w}w.parquet", False),
            (f"timestral_ifs_{w}w", FC_OUT / f"timestral_ifs_{w}w.parquet", True),
        ]
        for name, path, has_7q in arm_specs:
            if not path.exists():
                continue
            wide = _to_q_first(pd.read_parquet(path)).reindex(index=full_idx)
            predictions[name] = wide["q50"].loc[test_idx, sites]
            if has_7q:
                disp_df, chosen_q = donor_selected_dispatch(
                    kw, wide, trust, power, sched["calibrate"], sched["test"]
                )
                dispatch_fc[name] = disp_df
                if w == 6:
                    donor_q_sel[name] = chosen_q
                copula_frames.append(
                    copula_trust_peaks(
                        kw,
                        wide.loc[test_idx],
                        trust,
                        sched["test"],
                        native_elig,
                        w,
                        q_cols=COV_QCOLS,
                        q_levels=COV_QUANTILES,
                        method_name=f"{name}_copula",
                    )
                )
            else:
                copula_frames.append(
                    copula_trust_peaks(
                        kw,
                        wide.loc[test_idx],
                        trust,
                        sched["test"],
                        native_elig,
                        w,
                        q_cols=["q10", "q50", "q90"],
                        q_levels=[0.1, 0.5, 0.9],
                        method_name=f"{name}_copula",
                    )
                )
            if w == 6:
                sym_lo = np.full((len(test_idx), len(sites)), np.nan)
                sym_hi = np.full((len(test_idx), len(sites)), np.nan)
                cqr_lo = np.full((len(test_idx), len(sites)), np.nan)
                cqr_hi = np.full((len(test_idx), len(sites)), np.nan)
                for g in trust.unique():
                    dst = (trust == g).to_numpy()
                    q50_t_dst = wide["q50"].loc[test_idx, sites].to_numpy()[:, dst]
                    sc_t_dst = scale_w.loc[test_idx].to_numpy()[:, dst]
                    radius = interval_score(
                        kw.loc[cal_idx].to_numpy()[:, ~dst],
                        wide["q50"].loc[cal_idx, sites].to_numpy()[:, ~dst],
                        scale_w.loc[cal_idx].to_numpy()[:, ~dst],
                        kw.loc[test_idx].to_numpy()[:, dst],
                        q50_t_dst,
                        sc_t_dst,
                    )[0]
                    sym_lo[:, dst] = np.maximum(0.0, q50_t_dst - radius * sc_t_dst)
                    sym_hi[:, dst] = np.maximum(0.0, q50_t_dst + radius * sc_t_dst)
                    ev_c = cqr_interval_score(
                        kw.loc[cal_idx].to_numpy()[:, ~dst],
                        wide["q10"].loc[cal_idx, sites].to_numpy()[:, ~dst],
                        wide["q90"].loc[cal_idx, sites].to_numpy()[:, ~dst],
                        scale_w.loc[cal_idx].to_numpy()[:, ~dst],
                        kw.loc[test_idx].to_numpy()[:, dst],
                        wide["q10"].loc[test_idx, sites].to_numpy()[:, dst],
                        wide["q90"].loc[test_idx, sites].to_numpy()[:, dst],
                        scale_w.loc[test_idx].to_numpy()[:, dst],
                    )
                    cqr_lo[:, dst], cqr_hi[:, dst] = ev_c[6], ev_c[7]
                y_arr = kw.loc[test_idx, sites].to_numpy()
                cond_diag[f"{name}_native"] = conditional_interval_diagnostics(
                    np.maximum(0.0, wide["q10"].loc[test_idx, sites].to_numpy()),
                    np.maximum(0.0, wide["q90"].loc[test_idx, sites].to_numpy()),
                    y_arr,
                    test_idx,
                )
                cond_diag[f"{name}_sym_donor"] = conditional_interval_diagnostics(
                    sym_lo, sym_hi, y_arr, test_idx
                )
                cond_diag[f"{name}_cqr_donor"] = conditional_interval_diagnostics(
                    cqr_lo, cqr_hi, y_arr, test_idx
                )

        for base in ("profile", "pooled_gbm"):
            bp = TT_OUT / f"{base}_{w}w.parquet"
            if bp.exists():
                predictions[f"{base}_{w}w"] = pd.read_parquet(bp).loc[test_idx, sites]

    dp_path = TT_OUT / "direct_peaks.parquet"
    direct_base = pd.read_parquet(dp_path) if dp_path.exists() else pd.DataFrame()
    all_peaks = pd.concat([direct_base, *copula_frames], ignore_index=True)

    res = score_transfer(
        kw.loc[test_idx, sites],
        predictions,
        trust,
        {},
        power,
        split="test",
        direct_peaks=all_peaks,
        dispatch_forecasts_kw=dispatch_fc,
    )
    # Also score pure q50 battery dispatch for the 6w IFS models to separate covariate vs quantile gains
    q50_cmp = {}
    ifs_6w = [m for m in predictions if m.endswith("_ifs_6w")]
    if ifs_6w:
        r50 = score_transfer(
            kw.loc[test_idx, sites],
            {m: predictions[m] for m in ifs_6w},
            trust,
            {},
            power,
            split="test",
        )
        for row in (
            r50["summary"]
            .query("scope=='all' and metric=='battery_captured_pct'")
            .to_dict("records")
        ):
            q50_cmp[row["method"]] = round(float(row["estimate"]), 3)

    peak_sens = weighted_peak_sensitivity(res["trust_scores"], res["trust_days"])
    six_w_methods = sorted(m for m in predictions if m.endswith("_6w"))
    mcs_nmae = model_confidence_set(res["site_scores"], six_w_methods, "site_nmae_pct")
    mcs_batt = model_confidence_set(res["site_scores"], six_w_methods, "battery_captured_pct")
    mcs_df = pd.concat([mcs_nmae, mcs_batt], ignore_index=True)

    # Pre- vs post-release & bank-holiday split at 6w
    local_t = test_idx.tz_convert(LOCAL_TZ)
    ldates = local_t.tz_localize(None).normalize()
    hols = _holiday_set([2025, 2026])
    is_hol = np.asarray(ldates.isin(list(hols)), dtype=bool)
    is_post = np.asarray(ldates >= pd.Timestamp("2025-10-20"), dtype=bool)
    y_np = kw.loc[test_idx, sites].to_numpy(dtype=float)
    common_m = np.isfinite(y_np)
    for m in six_w_methods:
        common_m &= np.isfinite(predictions[m].to_numpy(dtype=float))

    def _mnmae(arr: np.ndarray, rmask: np.ndarray) -> float:
        mm = common_m & rmask[:, None]
        ae = np.where(mm, np.abs(arr - y_np), 0.0).sum(axis=0)
        den = np.where(mm, y_np, 0.0).sum(axis=0)
        ok_s = den > 0
        return (
            round(float(100.0 * np.mean(ae[ok_s] / den[ok_s])), 3) if ok_s.any() else float("nan")
        )

    splits_6w = {
        m: {
            "all_99d": _mnmae(
                predictions[m].to_numpy(dtype=float), np.ones(len(test_idx), dtype=bool)
            ),
            "pre_oct25_59d": _mnmae(predictions[m].to_numpy(dtype=float), ~is_post),
            "post_oct25_40d": _mnmae(predictions[m].to_numpy(dtype=float), is_post),
            "bank_holidays": _mnmae(predictions[m].to_numpy(dtype=float), is_hol),
        }
        for m in six_w_methods
    }

    # Copula 80% peak PI coverage across all 6 TSFM arms at 6w
    copula_pi = {}
    td_obs = res["trust_days"][["trust", "day", "actual_peak_kw", "members"]].drop_duplicates(
        ["trust", "day"]
    )
    td_obs["day"] = pd.to_datetime(td_obs["day"])
    for cf_df in copula_frames:
        if cf_df.empty or "6w" not in str(cf_df["method"].iloc[0]):
            continue
        mn = str(cf_df["method"].iloc[0])
        mg = td_obs.merge(
            cf_df.assign(day=pd.to_datetime(cf_df["day"])), on=["trust", "day"], how="inner"
        )
        if not mg.empty and "peak_q10" in mg.columns:
            in80 = (mg["actual_peak_kw"] >= mg["peak_q10"]) & (
                mg["actual_peak_kw"] <= mg["peak_q90"]
            )
            ms = mg["members"] > 1
            copula_pi[mn] = {
                "all_cov80_pct": round(float(100.0 * in80.mean()), 2),
                "multisite_cov80_pct": round(float(100.0 * in80[ms].mean()), 2)
                if ms.any()
                else float("nan"),
                "width80_pct_peak": round(
                    float(
                        100.0 * (mg["peak_q90"] - mg["peak_q10"]).sum() / mg["actual_peak_kw"].sum()
                    ),
                    2,
                ),
            }

    # Additional wholly unseen trusts (4 trusts)
    orig_trusts = set(panel.cohort.loc[panel.cohort.in_poc, "trust_id"])
    multi = set(trust.value_counts().loc[lambda n: n > 1].index)
    new_s = res["site_scores"].loc[lambda d: ~d.trust.isin(orig_trusts)]
    new_t = res["trust_scores"].loc[lambda d: ~d.trust.isin(orig_trusts)]
    new_summ, _ = summarise_transfer(new_s, new_t, multi)

    for k in ("summary", "paired", "site_scores", "trust_scores"):
        res[k].to_csv(FC_OUT / f"multitsfm_cov_{k}.csv", index=False)
    peak_sens.to_csv(FC_OUT / "multitsfm_cov_peak_sensitivity.csv", index=False)
    mcs_df.to_csv(FC_OUT / "multitsfm_cov_mcs.csv", index=False)
    new_summ.to_csv(FC_OUT / "multitsfm_cov_unseen_trusts.csv", index=False)

    out_json = {
        "summary": json.loads(res["summary"].round(4).to_json(orient="records")),
        "unseen_4_trusts_6w": json.loads(
            new_summ.query("scope=='all'").round(4).to_json(orient="records")
        ),
        "q50_battery_ablation_6w": q50_cmp,
        "donor_selected_quantiles_6w": donor_q_sel,
        "conditional_interval_diagnostics_6w": cond_diag,
        "peak_bias_and_weighting_sensitivity": json.loads(
            peak_sens.round(3).to_json(orient="records")
        ),
        "copula_peak_80pi_6w": copula_pi,
        "release_and_holiday_splits_6w": splits_6w,
        "mcs_6w": json.loads(mcs_df.round(4).to_json(orient="records")),
    }
    (FC_OUT / "multitsfm_cov_summary.json").write_text(
        json.dumps(out_json, indent=2, default=float) + "\n"
    )
    print("Saved multitsfm_cov_summary.json!", flush=True)
    return out_json


def run_chronos_latency(device: str = "cuda:0") -> dict:
    """Measure Chronos-2 (univariate and +IFS) accuracy and battery capture across real
    meter-delivery latencies (0h, 2h, 12h, 24h, 48h) at fixed 16:30 D-1 issue on strict
    original meter readings across the 90-site / 69-origin PoC benchmark."""
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "code/scripts/research_scope"))
    from meter_replay import block_interval, original_readings, per_site, site_summary

    cfg, panel = poc_setup()
    sites = panel.sites
    raw = panel.y_raw[sites]
    strict, _, _, _ = original_readings(PROJECT_ROOT / "code/data", raw)
    strict_kw = pd.DataFrame(strict * 2.0, index=raw.index, columns=sites)
    pipe = _checkpoint(device, threads=4)

    # Pre-test 2024 mean for leakage-free battery sizing
    mean_kw = strict_kw.loc["2024-01-01":"2024-12-31"].mean().to_numpy(dtype=float)
    p_rated = 0.20 * mean_kw
    e_cap = 2.0 * p_rated

    # Prepare 00 UTC D-1 IFS weather on the 69 PoC origins
    base_origins = poc.make_origins(
        panel,
        {**cfg, "data_lag_periods": 0},
        cfg["test_start"],
        cfg["test_end"],
        cfg["origin_stride_days"],
    )
    # Build pseudo transfer origins for load_transfer_weather
    from types import SimpleNamespace

    pseudo_origins = []
    for o in base_origins:
        stop = int(
            o.origin_pos
        )  # strictly completed interval before 16:30 (half-hour ending 16:30)
        pseudo_origins.append(
            SimpleNamespace(
                target_day=pd.Timestamp(o.target_day),
                history_stop=stop,
                target_pos=o.target_pos,
            )
        )
    wb = load_transfer_weather(strict_kw, pseudo_origins)
    cal_covs, era_t2m, era_wind, ifs_lead = (
        wb["cal_covs"],
        wb["era_t2m"],
        wb["era_wind"],
        wb["ifs_lead_slice"],
    )

    lags_h = (0, 2, 12, 24, 48)
    values = strict_kw.to_numpy(dtype="float32")
    pos_all = np.concatenate([o.target_pos for o in base_origins])
    y_obs = strict_kw.iloc[pos_all].to_numpy(dtype=float)  # (69*48, n_sites)
    dates_all = panel.local_date[pos_all]

    preds_uni: dict[int, np.ndarray] = {}
    preds_ifs: dict[int, np.ndarray] = {}
    ctx_len = 2016  # 6 weeks

    for lag_h in lags_h:
        t0 = time.time()
        lag_p = 2 * lag_h
        arr_u = np.full((len(pos_all), len(sites)), np.nan, dtype="float32")
        arr_i = np.full((len(pos_all), len(sites)), np.nan, dtype="float32")
        offset = 0
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device),
        ):
            for o, po in zip(base_origins, pseudo_origins, strict=True):
                n = len(o.target_pos)
                stop = po.history_stop - lag_p
                start = max(0, stop - ctx_len)
                steps = o.target_pos - stop
                h_len = int(steps[-1] + 1)
                fut_slice = slice(stop, stop + h_len)

                ctx_blk = values[start:stop]  # L x S
                ok_s = np.isfinite(ctx_blk).mean(axis=0) >= 0.80
                keep_idx = np.flatnonzero(ok_s)
                if len(keep_idx):
                    # Univariate
                    u_in = [{"target": ctx_blk[:, j]} for j in keep_idx]
                    ql_u, _ = pipe.predict_quantiles(
                        u_in, prediction_length=h_len, quantile_levels=[0.5], batch_size=128
                    )
                    qu = torch.stack([t[0] for t in ql_u]).float().cpu().numpy()[:, steps, 0]
                    arr_u[offset : offset + n, keep_idx] = qu.T

                    # Covariate (+IFS): build future weather spanning [stop, stop + h_len)
                    # Note: for slots in [stop, po.history_stop), ERA5 is already observed; for >= po.history_stop, use IFS
                    t_fut_base, w_fut_base = ifs_lead[po.target_day]
                    gap_len = po.history_stop - stop
                    i_in = []
                    for j in keep_idx:
                        p_cov = {k: v[start:stop] for k, v in cal_covs.items()}
                        f_cov = {k: v[fut_slice] for k, v in cal_covs.items()}
                        pt_r, pw_r = era_t2m[start:stop, j], era_wind[start:stop, j]
                        t0_f = (
                            float(pt_r[np.isfinite(pt_r)][0]) if np.isfinite(pt_r).any() else 10.0
                        )
                        w0_f = float(pw_r[np.isfinite(pw_r)][0]) if np.isfinite(pw_r).any() else 3.0
                        p_cov["t2m"] = (
                            pd.Series(pt_r).ffill().fillna(t0_f).to_numpy(dtype="float32")
                        )
                        p_cov["wind"] = (
                            pd.Series(pw_r).ffill().fillna(w0_f).to_numpy(dtype="float32")
                        )
                        if gap_len > 0:
                            gt_r = era_t2m[stop : po.history_stop, j]
                            gw_r = era_wind[stop : po.history_stop, j]
                            gt = (
                                pd.Series(gt_r)
                                .ffill()
                                .fillna(p_cov["t2m"][-1])
                                .to_numpy(dtype="float32")
                            )
                            gw = (
                                pd.Series(gw_r)
                                .ffill()
                                .fillna(p_cov["wind"][-1])
                                .to_numpy(dtype="float32")
                            )
                            f_cov["t2m"] = np.concatenate([gt, t_fut_base[:, j]])[:h_len]
                            f_cov["wind"] = np.concatenate([gw, w_fut_base[:, j]])[:h_len]
                        else:
                            f_cov["t2m"] = t_fut_base[:h_len, j]
                            f_cov["wind"] = w_fut_base[:h_len, j]
                        i_in.append(
                            {
                                "target": ctx_blk[:, j],
                                "past_covariates": p_cov,
                                "future_covariates": f_cov,
                            }
                        )
                    ql_i, _ = pipe.predict_quantiles(
                        i_in, prediction_length=h_len, quantile_levels=[0.5, 0.7], batch_size=128
                    )
                    qi = torch.stack([t[0] for t in ql_i]).float().cpu().numpy()[:, steps, 0]
                    arr_i[offset : offset + n, keep_idx] = qi.T
                offset += n
        preds_uni[lag_h] = arr_u
        preds_ifs[lag_h] = arr_i
        print(f"Chronos-2 latency {lag_h}h done in {time.time() - t0:.1f}s", flush=True)

    # Matched evaluation mask across all lags & both variants
    mask = np.isfinite(y_obs)
    for lag_h in lags_h:
        mask &= np.isfinite(preds_uni[lag_h]) & np.isfinite(preds_ifs[lag_h])

    # Daily battery capture across lags (matched complete 48-slot days)
    n_d, n_s = len(base_origins), len(sites)
    Y3 = y_obs.reshape(n_d, 48, n_s).transpose(0, 2, 1)  # n_d x n_s x 48
    comp = (
        mask.reshape(n_d, 48, n_s).all(axis=1)
        & np.isfinite(p_rated)[None, :]
        & (p_rated[None, :] > 0)
    )
    raw_pk = np.nanmax(Y3, axis=2)
    perf_pk = np.full((n_d, n_s), np.nan)
    for d_i in range(n_d):
        mk = comp[d_i]
        if mk.any():
            perf_pk[d_i, mk] = fx.plan_threshold(Y3[d_i, mk], p_rated[mk], e_cap[mk])
    perf_cut = float((raw_pk - perf_pk)[comp].sum())

    def _batt_cap(pred_2d: np.ndarray) -> float:
        F3 = pred_2d.reshape(n_d, 48, n_s).transpose(0, 2, 1)
        real_pk = np.full((n_d, n_s), np.nan)
        for d_i in range(n_d):
            mk = comp[d_i]
            if mk.any():
                th = fx.plan_threshold(np.maximum(F3[d_i, mk], 0.0), p_rated[mk], e_cap[mk])
                real_pk[d_i, mk] = fx.realised_peak(th, Y3[d_i, mk], p_rated[mk], e_cap[mk])
        return round(float(100.0 * (raw_pk - real_pk)[comp].sum() / perf_cut), 2)

    rng = np.random.default_rng(20261130)
    out = {
        "matched_cells": int(mask.sum()),
        "matched_complete_site_days": int(comp.sum()),
        "sites": int(mask.any(axis=0).sum()),
        "origins": n_d,
        "lags_hours": list(lags_h),
        "chronos2_univariate": {},
        "chronos2_ifs": {},
    }
    for label, store in (("chronos2_univariate", preds_uni), ("chronos2_ifs", preds_ifs)):
        ests = {h: per_site(y_obs, store[h], mask) for h in lags_h}
        for h in lags_h:
            rec = site_summary(ests[h], rng)
            rec["battery_captured_pct"] = _batt_cap(store[h])
            if h > 0:
                diff = site_summary(ests[h] - ests[0], rng)
                diff["95_origin_pair_block"] = block_interval(
                    dates_all, y_obs, mask, store[h], store[0], rng
                )
                rec["minus_0h"] = diff
            out[label][f"{h}h"] = rec

    TT_OUT.mkdir(parents=True, exist_ok=True)
    (TT_OUT / "chronos2_meter_latency.json").write_text(json.dumps(out, indent=2) + "\n")
    (FC_OUT / "chronos2_meter_latency.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Saved chronos2_meter_latency.json!", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "multitsfm", "latency"], default="all")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.stage in ("all", "latency"):
        run_chronos_latency(args.device)
    if args.stage in ("all", "multitsfm"):
        run_multitsfm_covariates()


if __name__ == "__main__":
    main()
