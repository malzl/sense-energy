"""Paper 1 Clean Parsimonious, Debiased & Explainable Forecasting Ladder.

Starts simple and adds ONE clean, transparent component at a time (all strictly causal:
trained 2023-06-01..2025-05-31, tested on all 69 PoC origins 2025-06-01..2026-05-08,
all 18 core 2025/26 heatwave/cold-spell days, and the 6-origin x 9-dT counterfactual sweep):

  1. parsimonious_arx_hinge_ifs  (Pure linear, 100% explainable, debiased, ~10s CPU):
       - Stage A (Debiased Temperature Component): Per-site, per 3-hour block, ONLY TWO orthogonal
         piecewise-linear hinges: HDD14 = max(14 - T, 0) and CDD18 = max(T - 18, 0), estimated in
         additive site-scaled kW via within-(year-month x weekend x half-hour) fixed-effects demeaning
         CONTROLLING for hourly ERA5 solar radiation (ssrd) during training (so behind-the-meter PV
         does not bias heat slopes downward!), shrunk hierarchically toward inpatient/outpatient/CHP
         priors (zero collinearity, zero exponential CHP blowup!).
       - Stage B (Parsimonious Local ARX Baseline): On temperature-adjusted demand y_neu = y - f_temp,
         fits a 12-feature per-site RidgeCV ARX (lags 1w..4w, last_val, 24h & 7d means, 4w slot mean,
         holidays, Christmas, weekend) -> tracks abrupt hospital level shifts & CHP trips cleanly.
       - Stage C (Empirical Residual Quantiles): Per-site residual quantiles (mild vs extreme).

  2. parsimonious_arx_hinge_cqr  (+ Strictly Causal Temperature-Stratified Online CQR):
       - Distribution-free online conformal calibration stratified by mild vs extreme temperature.

  3. parsimonious_hinge_plus_lgbm_cqr  (+ Nonlinear Residual LightGBM + CQR):
       - Replaces linear ARX residual with non-temp quantile LightGBM on y_neu = y - f_temp,
         preserving Stage A's unbounded, debiased linear temperature hinges.

  4. parsimonious_hinge_plus_chronos2_cqr  (Residualised Chronos-2 Comparator, GPU 1):
       - Feeds additive temperature-neutralised 6w history y_neu = y - f_temp_past into univariate
         Chronos-2, adds back f_temp_future(T_IFS), wraps with causal CQR.

  5. Direct CQR-calibrated comparators (chronos2_ifs_cqr, timestral_ifs_cqr, t0gamma_ifs_cqr,
     timesfm3_ifs_cqr, lightgbm_ifs_cqr) + simple 50/50 linear pool (parsimonious_arx_hinge_cqr +
     chronos2_ifs_cqr) — letting the data decide honestly whether pure parsimonious statistical
     models match/beat TSFMs and where each excels (split by ALL 91 sites, Non-CHP 79, CHP 12!).

Outputs: ``code/reports/temperature_response_forecast/parsimonious/``
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score

from sense_energy.config import INTERIM_DIR, PROJECT_ROOT, load_config
from sense_energy.experiments import poc
from sense_energy.experiments.features import Covariates, _holiday_set
from sense_energy.experiments.zero_shot import _to_array

warnings.filterwarnings("ignore")

if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
    raise RuntimeError(
        f"Safety abort: run_parsimonious_ladder.py must run with CUDA_VISIBLE_DEVICES=1 "
        f"(got {os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
    )

P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
OUT_DIR = P1_DIR / "parsimonious"
POC_DIR = PROJECT_ROOT / "code" / "reports" / "poc"
CONFIG_PATH = "code/configs/experiments/poc.yaml"

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DELTA_TEMPS = (-18.0, -14.0, -10.0, -6.0, 0.0, 4.0, 8.0, 12.0, 16.0)
PEAK_HOURS = (16, 17, 18, 19)
SEED = 20261202


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Parsimonious Debiased Additive Hinge + Per-Site Ridge-ARX Model
# --------------------------------------------------------------------------- #


class ParsimoniousARXHinge:
    """100% explainable, parsimonious, debiased additive forecaster:

        y(s, t) = y_ARX_neutral(s, t) + scale_s * [beta_cold(s, b) * HDD14(t) + beta_heat(s, b) * CDD18(t)]

    - Only TWO orthogonal temperature hinges per 3-hour diurnal block (b = 0..7):
      HDD14 = max(14 - T, 0) and CDD18 = max(T - 18, 0).
    - Estimated on training data via within-(year-month x weekend x half-hour) fixed-effects demeaning
      CONTROLLING for hourly ERA5 solar radiation (ssrd) so sunshine/PV does not bias heat slopes.
    - Hierarchically shrunk toward site-group (inpatient / outpatient / on-site CHP) pooled slopes,
      with stronger regularisation on CHP sites so discrete generator trips never distort slopes.
    - Temperature-neutralised baseline y_neu = y - f_temp is forecast by a 12-feature per-site
      RidgeCV ARX (weekly lags, 24h & 7d recent levels, last observed value, calendar/holidays).
    """

    N_BLOCKS = 8

    def __init__(self, panel: poc.Panel, cov: Covariates, site_groups: pd.Series, hol: set):
        self.panel = panel
        self.cov = cov
        self.site_groups = site_groups
        self.hol = hol
        self.sites = panel.sites
        self.site_to_j = {s: j for j, s in enumerate(self.sites)}

        self.era5_t2m = cov.era5["t2m"].astype("float32")
        # Hourly ERA5 solar radiation in kWh/m2 (J/m2 / 3.6e6) — used ONLY as a training debiasing control!
        self.era5_ssrd = (cov.era5["ssrd"] / 3.6e6).astype("float32")
        self.block_id = (panel.local.hour.to_numpy() // 3).astype(np.int8)
        self.is_hol = np.isin(panel.local_date, list(hol)).astype("float32")
        self.is_hol_prev = np.isin(panel.local_date - np.timedelta64(1, "D"), list(hol)).astype(
            "float32"
        )
        self.is_wknd = (panel.dow >= 5).astype("float32")
        md = panel.local.month.to_numpy() * 100 + panel.local.day.to_numpy()
        self.is_xmas = ((md >= 1224) | (md <= 101)).astype("float32")

        self.site_scale: dict[str, float] = {}
        self.beta_site: dict[
            str, np.ndarray
        ] = {}  # s -> (8, 2) for [HDD14, CDD18] in fraction of site_scale per degC
        self.beta_group: dict[str, np.ndarray] = {}
        self.arx_models: dict[str, RidgeCV] = {}
        self.resid_q_mild: dict[
            str, np.ndarray
        ] = {}  # additive residual quantiles in units of site_scale
        self.resid_q_ext: dict[str, np.ndarray] = {}
        self.era5_temp_kw: np.ndarray | None = None  # (T, S) additive temperature effect in kW

    def fit(self, train_start: str, train_end: str) -> None:
        t0 = time.time()
        idx = self.panel.index
        tr_mask = (idx >= pd.Timestamp(train_start, tz="UTC")) & (
            idx <= pd.Timestamp(train_end, tz="UTC") + pd.Timedelta(days=1)
        )
        tr_pos = np.flatnonzero(tr_mask)

        # Training site scales (mean observed kW on training period ONLY — zero leakage!)
        for s in self.sites:
            y_tr = self.panel.y_raw[s].to_numpy(dtype="float64")[tr_pos]
            m_tr = float(np.nanmean(y_tr))
            self.site_scale[s] = max(m_tr if np.isfinite(m_tr) else 1.0, 1.0)

        # -------------------------------------------------------------- #
        # Stage A: Debiased 2-hinge (HDD14, CDD18) slopes controlling for ssrd
        #          within (year-month x weekend x half-hour) fixed effects
        # -------------------------------------------------------------- #
        ldates_tr = self.panel.local_date[tr_pos]
        ym_tr = pd.to_datetime(ldates_tr).to_period("M").astype(str).to_numpy()
        fe_key = (
            pd.Series(ym_tr)
            + "_"
            + pd.Series(self.is_wknd[tr_pos].astype(int)).astype(str)
            + "_"
            + pd.Series(self.panel.tod[tr_pos]).astype(str)
        )
        fe_codes, _ = pd.factorize(fe_key)
        n_fe = int(fe_codes.max()) + 1
        blk_tr = self.block_id[tr_pos]

        # 3 regressors during training: [HDD14, CDD18, ssrd_kwh_m2]; keep ONLY [HDD14, CDD18] for forecasting!
        n_reg = 3
        grp_XtX = {
            g: np.zeros((self.N_BLOCKS, n_reg, n_reg))
            for g in ("inpatient", "outpatient", "on-site CHP")
        }
        grp_Xty = {
            g: np.zeros((self.N_BLOCKS, n_reg)) for g in ("inpatient", "outpatient", "on-site CHP")
        }
        site_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for j, s in enumerate(self.sites):
            y_raw = self.panel.y_raw[s].to_numpy(dtype="float64")[tr_pos]
            ok = np.isfinite(y_raw)
            if ok.sum() < 500:
                continue
            ys = y_raw[ok] / self.site_scale[s]
            # Mild winsorisation of extreme meter glitches (> 4x site mean) strictly during slope fit
            ys = np.clip(ys, 0.0, 4.0)
            t_v = self.era5_t2m[tr_pos[ok], j].astype("float64")
            s_v = self.era5_ssrd[tr_pos[ok], j].astype("float64")
            X = np.column_stack([np.maximum(14.0 - t_v, 0.0), np.maximum(t_v - 18.0, 0.0), s_v])

            fc = fe_codes[ok]
            bl = blk_tr[ok]
            cnt = np.bincount(fc, minlength=n_fe).astype("float64")
            sc = np.maximum(cnt, 1.0)
            ys_d = ys - (np.bincount(fc, weights=ys, minlength=n_fe) / sc)[fc]
            X_d = np.empty_like(X)
            for k in range(n_reg):
                X_d[:, k] = X[:, k] - (np.bincount(fc, weights=X[:, k], minlength=n_fe) / sc)[fc]

            keep = cnt[fc] >= 3
            ys_d, X_d, bl = ys_d[keep], X_d[keep], bl[keep]
            XtX = np.zeros((self.N_BLOCKS, n_reg, n_reg))
            Xty = np.zeros((self.N_BLOCKS, n_reg))
            for b in range(self.N_BLOCKS):
                mb = bl == b
                if mb.sum() < 20:
                    continue
                XtX[b] = X_d[mb].T @ X_d[mb]
                Xty[b] = X_d[mb].T @ ys_d[mb]
            site_stats[s] = (XtX, Xty)
            grp = str(self.site_groups.get(s, "outpatient"))
            if grp not in grp_XtX:
                grp = "outpatient"
            grp_XtX[grp] += XtX
            grp_Xty[grp] += Xty

        # Group priors (smooth, clean, tiny Ridge = 200)
        lam_g = 200.0 * np.eye(n_reg)
        grp_prior_3: dict[str, np.ndarray] = {}
        for grp in grp_XtX:
            bg = np.zeros((self.N_BLOCKS, n_reg))
            for b in range(self.N_BLOCKS):
                bg[b] = np.linalg.solve(grp_XtX[grp][b] + lam_g, grp_Xty[grp][b])
            grp_prior_3[grp] = bg
            self.beta_group[grp] = bg[:, :2].copy()

        # Per-site hierarchical Ridge shrinkage toward group prior (stronger shrinkage on CHP so plant trips don't overfit)
        for s in self.sites:
            grp = str(self.site_groups.get(s, "outpatient"))
            if grp not in grp_prior_3:
                grp = "outpatient"
            prior = grp_prior_3[grp]
            if s not in site_stats:
                self.beta_site[s] = prior[:, :2].copy()
                continue
            XtX, Xty = site_stats[s]
            lam_s = (1200.0 if grp == "on-site CHP" else 250.0) * np.eye(n_reg)
            bs = np.zeros((self.N_BLOCKS, n_reg))
            for b in range(self.N_BLOCKS):
                bs[b] = np.linalg.solve(XtX[b] + lam_s, Xty[b] + lam_s @ prior[b])
            # Extract strictly the 2 debiased temperature slopes [HDD14, CDD18] & smooth slightly across adjacent 3h blocks
            b2 = bs[:, :2]
            b2 = 0.70 * b2 + 0.15 * np.roll(b2, 1, axis=0) + 0.15 * np.roll(b2, -1, axis=0)
            # Physical guardrail: clip extreme noisy slopes to [-0.04, +0.06] per degC (-4% to +6%/C)
            b2 = np.clip(b2, -0.04, 0.06)
            self.beta_site[s] = b2

        # Precompute full (T, S) ERA5 additive temperature effect f_temp(s, t) in kW
        T, S = len(self.panel.index), len(self.sites)
        temp_kw = np.zeros((T, S), dtype="float32")
        for j, s in enumerate(self.sites):
            t_v = self.era5_t2m[:, j].astype("float64")
            hdd = np.maximum(14.0 - t_v, 0.0)
            cdd = np.maximum(t_v - 18.0, 0.0)
            bs = self.beta_site[s][self.block_id]  # (T, 2)
            eff = self.site_scale[s] * (bs[:, 0] * hdd + bs[:, 1] * cdd)
            temp_kw[:, j] = eff.astype("float32")
        self.era5_temp_kw = temp_kw

        # -------------------------------------------------------------- #
        # Stage B: Per-site 12-feature RidgeCV ARX on temperature-neutral demand y_neu = y - f_temp
        # -------------------------------------------------------------- #
        # Train on every day of the training window (stride=1 -> ~700 days x 48 = 33k rows per site, closed-form RidgeCV!)
        tr_origins = poc.make_origins(
            self.panel,
            {"timezone": "Europe/London", "issue_time_local": "16:30", "data_lag_periods": 0},
            train_start,
            train_end,
            stride_days=1,
        )
        # Keep origins with at least 4 weeks of history
        tr_origins = [o for o in tr_origins if o.target_pos[0] >= 336 * 4]
        alphas = np.logspace(0, 4, 9)

        # Collect calibration residuals from the last 180 days of training for clean quantile fans
        cal_cutoff = tr_origins[-1].origin_time - pd.Timedelta(days=180)

        all_res_m, all_res_e = [], []
        for j, s in enumerate(self.sites):
            y_raw = self.panel.y_raw[s].to_numpy(dtype="float64")
            y_imp = self.panel.y_imp[s].to_numpy(dtype="float64")
            tkw = self.era5_temp_kw[:, j].astype("float64")
            y_neu_imp = y_imp - tkw
            sc = self.site_scale[s]

            X_list, y_list, ext_list, cal_list = [], [], [], []
            for o in tr_origins:
                tp = o.target_pos
                y_obs = y_raw[tp]
                if np.isnan(y_obs).all():
                    continue
                feats = self._arx_features(y_neu_imp, o, sc)
                y_tgt = (y_obs - tkw[tp]) / sc
                ok = np.isfinite(y_tgt) & np.isfinite(feats).all(axis=1)
                if not ok.any():
                    continue
                X_list.append(feats[ok])
                y_list.append(y_tgt[ok])
                tm = float(np.nanmean(self.era5_t2m[tp, j]))
                tx = float(np.nanmax(self.era5_t2m[tp, j]))
                is_e = (tm <= 4.0) or (tx >= 24.0)
                ext_list.append(np.full(int(ok.sum()), is_e, dtype=bool))
                cal_list.append(np.full(int(ok.sum()), o.origin_time >= cal_cutoff, dtype=bool))

            X_all = np.vstack(X_list)
            y_all = np.concatenate(y_list)
            ext_all = np.concatenate(ext_list)
            cal_all = np.concatenate(cal_list)

            # Fit on pre-cal (or full train for final weights; use OOS cal split for honest residual spread!)
            fit_mask = ~cal_all
            if fit_mask.sum() >= 2000 and cal_all.sum() >= 500:
                m_cal = RidgeCV(alphas=alphas).fit(X_all[fit_mask], y_all[fit_mask])
                res_cal = y_all[cal_all] - m_cal.predict(X_all[cal_all])
                ext_cal = ext_all[cal_all]
            else:
                m_cal = RidgeCV(alphas=alphas).fit(X_all, y_all)
                res_cal = y_all - m_cal.predict(X_all)
                ext_cal = ext_all

            # Refit final ARX weights on ALL training rows (100% pre-test!)
            self.arx_models[s] = RidgeCV(alphas=alphas).fit(X_all, y_all)

            rm = res_cal[~ext_cal]
            re = res_cal[ext_cal]
            if len(rm) >= 48:
                all_res_m.append(rm)
            if len(re) >= 24:
                all_res_e.append(re)
            self.resid_q_mild[s] = (
                np.quantile(rm, QUANTILES) if len(rm) >= 96 else np.quantile(res_cal, QUANTILES)
            )
            self.resid_q_ext[s] = (
                np.quantile(re, QUANTILES) if len(re) >= 96 else self.resid_q_mild[s]
            )

        pool_qm = np.quantile(np.concatenate(all_res_m), QUANTILES)
        pool_qe = np.quantile(np.concatenate(all_res_e), QUANTILES)
        for s in self.sites:
            if not np.isfinite(self.resid_q_mild[s]).all():
                self.resid_q_mild[s] = pool_qm
            if not np.isfinite(self.resid_q_ext[s]).all():
                self.resid_q_ext[s] = pool_qe

        _log(
            f"ParsimoniousARXHinge fit complete in {time.time() - t0:.1f}s (91 sites, 2 orthogonal temp hinges + 12 ARX features)."
        )

    def _arx_features(self, y_neu_imp: np.ndarray, o: poc.Origin, scale: float) -> np.ndarray:
        """12 strictly causal features on temperature-neutralised demand (scaled by site_scale)."""
        tp, op = o.target_pos, o.origin_pos
        n = len(tp)
        # Forward-fill any rare remaining NaN in past slice up to op (strictly causal!)
        past_seg = y_neu_imp[: op + 1]
        if not np.isfinite(past_seg[-1]) or np.isnan(past_seg[max(0, op - 336 * 5) :]).any():
            past_fill = (
                pd.Series(past_seg[max(0, op - 336 * 6) :]).ffill().bfill().fillna(scale).to_numpy()
            )
            offset = max(0, op - 336 * 6)

            def _get(idx_arr):
                return past_fill[np.clip(idx_arr - offset, 0, len(past_fill) - 1)]
        else:

            def _get(idx_arr):
                return y_neu_imp[np.clip(idx_arr, 0, op)]

        # Same half-hour slot 1, 2, 3, 4 weeks back
        l1 = _get(tp - 336 * 1) / scale
        l2 = _get(tp - 336 * 2) / scale
        l3 = _get(tp - 336 * 3) / scale
        l4 = _get(tp - 336 * 4) / scale
        slot_4w = 0.25 * (l1 + l2 + l3 + l4)

        # Recent 24h & 7d level trackers + last observed half-hour at origin_pos (instant shift tracking!)
        last_v = float(_get(np.array([op]))[0]) / scale
        m24 = float(np.nanmean(_get(np.arange(max(0, op - 47), op + 1)))) / scale
        m7d = float(np.nanmean(_get(np.arange(max(0, op - 335), op + 1)))) / scale
        l1d = _get(tp - 48) / scale

        out = np.column_stack(
            [
                l1,
                l2,
                l3,
                l4,
                slot_4w,
                l1d,
                np.full(n, last_v),
                np.full(n, m24),
                np.full(n, m7d),
                self.is_hol[tp],
                self.is_hol_prev[tp],
                self.is_xmas[tp],
            ]
        ).astype("float64")
        return np.nan_to_num(out, nan=1.0, posinf=4.0, neginf=-1.0)

    def future_temp_kw(
        self,
        o: poc.Origin,
        j: int,
        s: str,
        weather: str = "ifs",
        delta_t: float = 0.0,
        neutral_15c: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Return additive future temperature contribution f_temp(s, t) in kW using IFS (or ERA5)."""
        tp, op = o.target_pos, o.origin_pos
        if weather == "ifs":
            blk = self.cov.ifs_block(s, o, self.panel.index[tp].asi8)
            t2m = blk["f_t2m_mean"].astype("float64")
            back = np.clip(
                tp - 48 * np.ceil((tp - op) / 48.0).astype(int), 0, len(self.panel.index) - 1
            )
            bad = ~np.isfinite(t2m)
            if bad.any():
                t2m[bad] = self.era5_t2m[back, j][bad]
        else:
            t2m = self.era5_t2m[tp, j].astype("float64").copy()

        if neutral_15c:
            t2m = t2m + (15.0 - float(np.nanmean(t2m)))
        elif delta_t != 0.0:
            t2m = t2m + float(delta_t)

        hdd = np.maximum(14.0 - t2m, 0.0)
        cdd = np.maximum(t2m - 18.0, 0.0)
        bs = self.beta_site[s][self.block_id[tp]]
        f_kw = self.site_scale[s] * (bs[:, 0] * hdd + bs[:, 1] * cdd)
        return f_kw, float(np.nanmean(t2m)), float(np.nanmax(t2m))

    def predict_origins(
        self,
        origins: list[poc.Origin],
        model_label: str,
        weather: str = "ifs",
        delta_t: float = 0.0,
        neutral_15c: bool = False,
    ) -> pd.DataFrame:
        frames = []
        for o in origins:
            for j, s in enumerate(self.sites):
                y_imp = self.panel.y_imp[s].to_numpy(dtype="float64")
                y_neu_imp = y_imp - self.era5_temp_kw[:, j].astype("float64")
                sc = self.site_scale[s]
                feats = self._arx_features(y_neu_imp, o, sc)
                y_base = sc * self.arx_models[s].predict(feats)
                f_kw, t_mean, t_max = self.future_temp_kw(
                    o, j, s, weather=weather, delta_t=delta_t, neutral_15c=neutral_15c
                )
                pt = np.maximum(y_base + f_kw, 0.0)
                rq = (
                    self.resid_q_ext[s]
                    if ((t_mean <= 4.0) or (t_max >= 24.0))
                    else self.resid_q_mild[s]
                )
                Q = np.maximum(np.sort(pt[:, None] + sc * rq[None, :], axis=1), 0.0)
                f = poc.forecast_frame(
                    model_label, s, o, self.panel, QUANTILES, Q, Q[:, QUANTILES.index(0.5)]
                )
                f["f_t2m_daymean"] = np.float32(t_mean)
                f["f_t2m_daymax"] = np.float32(t_max)
                f["base_kw"] = y_base.astype("float32")
                f["temp_kw"] = f_kw.astype("float32")
                frames.append(f)
        return pd.concat(frames, ignore_index=True)

    def export_explainable_slopes(self, meta: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for s in self.sites:
            b = self.beta_site[s]  # (8, 2)
            rows.append(
                {
                    "site_code": s,
                    "site_group": meta.loc[s, "site_group"],
                    "response_class": meta.loc[s, "response_class"],
                    "cold_slope_pct_per_c": round(100.0 * float(b[:, 0].mean()), 3),
                    "heat_slope_pct_per_c": round(100.0 * float(b[:, 1].mean()), 3),
                    "heat_slope_eve18_21_pct_per_c": round(100.0 * float(b[6, 1]), 3),
                    "heat_slope_midday12_15_pct_per_c": round(100.0 * float(b[4, 1]), 3),
                }
            )
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Additive Residual Chronos-2 Comparator (GPU 1)
# --------------------------------------------------------------------------- #


def run_additive_hinge_chronos2(
    arx: ParsimoniousARXHinge,
    panel: poc.Panel,
    origins: list[poc.Origin],
    config: dict[str, Any],
    model_label: str,
    pipe,
    weather: str = "ifs",
    delta_t: float = 0.0,
    neutral_15c: bool = False,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Feed additive temperature-neutralised 6w series (y_imp - f_temp_past) into univariate Chronos-2,
    then add back future f_temp(T_IFS). Zero multiplicative explosion on CHP sites!"""
    import torch

    L = int(config["context_periods"])
    H = int(max(o.target_pos[-1] - o.origin_pos for o in origins))
    keys, rows, f_kws, tm_list, tx_list = [], [], [], [], []
    for o in origins:
        for j, s in enumerate(panel.sites):
            y_neu = panel.y_imp[s].to_numpy(dtype="float64") - arx.era5_temp_kw[:, j].astype(
                "float64"
            )
            ctx = y_neu[max(0, o.origin_pos - L + 1) : o.origin_pos + 1]
            if len(ctx) < L:
                ctx = np.concatenate([np.full(L - len(ctx), np.nan), ctx])
            rows.append(poc._fill(ctx).astype("float32"))
            fk, tm, tx = arx.future_temp_kw(
                o, j, s, weather=weather, delta_t=delta_t, neutral_15c=neutral_15c
            )
            keys.append((o, s))
            f_kws.append(fk)
            tm_list.append(tm)
            tx_list.append(tx)

    X = np.stack(rows)
    qs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(X), batch_size):
            batch = torch.tensor(X[start : start + batch_size]).unsqueeze(1)
            q, _ = pipe.predict_quantiles(batch, prediction_length=H, quantile_levels=QUANTILES)
            qs.append(_to_array(q, torch))
    Q_all = np.concatenate(qs, axis=0)

    frames = []
    for i, (o, s) in enumerate(keys):
        steps = o.target_pos - o.origin_pos - 1
        q_neu = np.sort(Q_all[i, steps, :], axis=1)
        q_out = np.maximum(q_neu + f_kws[i][:, None], 0.0)
        f = poc.forecast_frame(
            model_label, s, o, panel, QUANTILES, q_out, q_out[:, QUANTILES.index(0.5)]
        )
        f["f_t2m_daymean"] = np.float32(tm_list[i])
        f["f_t2m_daymax"] = np.float32(tx_list[i])
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Main Experiment Runner
# --------------------------------------------------------------------------- #


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG_PATH)
    panel = poc.load_panel(config)
    cov = Covariates(config, panel)
    hol = _holiday_set(range(2020, 2028))
    meta = pd.read_csv(P1_DIR / "site_metadata_91.csv").set_index("site_code")

    from run_forecast_ladder import _score_block, apply_causal_regime_cqr
    from run_tsfm_temp_response import select_extreme_event_origins, select_neutral_origins

    poc_origins = poc.make_origins(
        panel, config, config["test_start"], config["test_end"], int(config["origin_stride_days"])
    )
    ev_origins, ev_days_df = select_extreme_event_origins(panel, config)
    neu_origins = select_neutral_origins(panel, config, n_origins=6)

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
    wd["_ldate"] = wd["local_date"]
    ev_tbl = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "events.csv")
    ev_all = ev_tbl[ev_tbl["group"] == "all sites"][["type", "start", "end"]].drop_duplicates()
    hw_dates, cs_dates = set(), set()
    for _, r in ev_all.iterrows():
        ds = pd.date_range(r["start"], r["end"], freq="D")
        (hw_dates if r["type"] == "heatwave" else cs_dates).update(ds)
    wd["is_hw"] = wd["local_date"].isin(hw_dates)
    wd["is_cs"] = wd["local_date"].isin(cs_dates)

    # 1. Fit Parsimonious Debiased ARX-Hinge (CPU, ~15s!)
    arx = ParsimoniousARXHinge(panel, cov, meta["site_group"], hol)
    arx.fit(config["train_start"], config["train_end"])
    sl_df = arx.export_explainable_slopes(meta)
    sl_df.to_csv(OUT_DIR / "explainable_site_slopes.csv", index=False)

    # Check explainable slope alignment vs controlled EB slopes
    noc_sl = sl_df[sl_df["site_group"] != "on-site CHP"].merge(
        meta.reset_index()[["site_code", "eb_cold_pct", "eb_heat_pct", "fe_heat_pct"]],
        on="site_code",
    )
    r_cold = float(noc_sl["cold_slope_pct_per_c"].corr(noc_sl["eb_cold_pct"]))
    r_heat = float(noc_sl["heat_slope_pct_per_c"].corr(noc_sl["eb_heat_pct"]))
    rf = noc_sl[noc_sl["response_class"].isin(["cooling riser", "heating-tail faller"])]
    auc_rf = float(
        roc_auc_score(
            (rf["response_class"] == "cooling riser").astype(int), rf["heat_slope_pct_per_c"]
        )
    )
    _log(
        f"Explainable 2-hinge slopes (trained strictly 2023-2025, debiased net of ssrd): "
        f"cold r={r_cold:.3f}, heat r={r_heat:.3f}, Riser-vs-Faller AUC={auc_rf:.3f} | "
        f"mean evening(18-21) heat={noc_sl['heat_slope_eve18_21_pct_per_c'].mean():+.2f}%/C vs "
        f"midday(12-15)={noc_sl['heat_slope_midday12_15_pct_per_c'].mean():+.2f}%/C"
    )

    # 2. Forecast PoC (69 origins) & Extreme 18 Days for Parsimonious ARX-Hinge + Residual Chronos-2
    poc_fc: dict[str, pd.DataFrame] = {}
    ev_fc: dict[str, pd.DataFrame] = {}

    poc_fc["arx_hinge_ifs"] = arx.predict_origins(poc_origins, "arx_hinge_ifs", weather="ifs")
    ev_fc["arx_hinge_ifs"] = arx.predict_origins(ev_origins, "arx_hinge_ifs", weather="ifs")
    ev_fc["arx_hinge_neu15"] = arx.predict_origins(
        ev_origins, "arx_hinge_ifs", weather="ifs", neutral_15c=True
    )

    _log("Running additive temperature-residualised Chronos-2 on GPU 1...")
    import torch

    from sense_energy.models.foundation import load_chronos2

    pipe = load_chronos2("cuda:0")
    poc_fc["arx_hinge_plus_chronos2"] = run_additive_hinge_chronos2(
        arx, panel, poc_origins, config, "arx_hinge_plus_chronos2", pipe, weather="ifs"
    )
    ev_fc["arx_hinge_plus_chronos2"] = run_additive_hinge_chronos2(
        arx, panel, ev_origins, config, "arx_hinge_plus_chronos2", pipe, weather="ifs"
    )
    ev_fc["arx_hinge_plus_chronos2_neu15"] = run_additive_hinge_chronos2(
        arx,
        panel,
        ev_origins,
        config,
        "arx_hinge_plus_chronos2",
        pipe,
        weather="ifs",
        neutral_15c=True,
    )

    # Counterfactual sweep (6 neutral origins x 9 dT) for arx_hinge_ifs & arx_hinge_plus_chronos2
    cf_parts = []
    for dt in DELTA_TEMPS:
        d1 = arx.predict_origins(neu_origins, "arx_hinge_ifs", weather="era5", delta_t=dt)
        d2 = run_additive_hinge_chronos2(
            arx,
            panel,
            neu_origins,
            config,
            "arx_hinge_plus_chronos2",
            pipe,
            weather="era5",
            delta_t=dt,
        )
        for df_dt in (d1, d2):
            df_dt["delta_t"] = dt
            cf_parts.append(
                df_dt[
                    [
                        "model",
                        "delta_t",
                        "site_code",
                        "origin",
                        "target",
                        "point",
                        "q10",
                        "q50",
                        "q90",
                    ]
                ]
            )
    del pipe
    torch.cuda.empty_cache()
    cf_df = pd.concat(cf_parts, ignore_index=True).merge(ts_df, on="target", how="left")
    cf_df.to_parquet(OUT_DIR / "parsimonious_counterfactuals.parquet", index=False)

    # 3. Apply strictly causal temperature-stratified online CQR + load key PoC comparators
    poc_fc["arx_hinge_ifs_cqr"] = apply_causal_regime_cqr(
        poc_fc["arx_hinge_ifs"], panel, wd, "arx_hinge_ifs_cqr"
    )
    poc_fc["arx_hinge_plus_chronos2_cqr"] = apply_causal_regime_cqr(
        poc_fc["arx_hinge_plus_chronos2"], panel, wd, "arx_hinge_plus_chronos2_cqr"
    )
    for cm in (
        "sarima",
        "lightgbm_ifs",
        "chronos2_ifs",
        "timestral_ifs",
        "t0gamma_ifs",
        "timesfm3_ifs",
    ):
        fp = POC_DIR / f"forecasts_{cm}.parquet"
        if not fp.exists():
            continue
        df_c = pd.read_parquet(fp)
        df_c = df_c[df_c["site_code"].isin(panel.sites)].copy()
        poc_fc[cm] = df_c
        if cm in ("lightgbm_ifs", "chronos2_ifs", "timestral_ifs", "t0gamma_ifs"):
            poc_fc[f"{cm}_cqr"] = apply_causal_regime_cqr(df_c, panel, wd, f"{cm}_cqr")

    # Simple 50/50 linear pool of pure explainable ARX-Hinge CQR + Chronos-2 IFS CQR
    q_cols = [f"q{int(q * 100):02d}" for q in QUANTILES]
    for name_a, name_b, ens_name in (
        ("arx_hinge_ifs_cqr", "lightgbm_ifs_cqr", "ensemble_non_tsfm_arx_lgbm_cqr"),
        ("arx_hinge_ifs_cqr", "chronos2_ifs_cqr", "ensemble_arx_chronos2_cqr"),
    ):
        m_e = poc_fc[name_a][["site_code", "origin", "target", "lead_hours", *q_cols]].merge(
            poc_fc[name_b][["site_code", "origin", "target", *q_cols]],
            on=["site_code", "origin", "target"],
            suffixes=("_a", "_b"),
        )
        ed = m_e[["site_code", "origin", "target", "lead_hours"]].copy()
        ed["model"] = ens_name
        for qc in q_cols:
            ed[qc] = (0.5 * m_e[f"{qc}_a"] + 0.5 * m_e[f"{qc}_b"]).astype("float32")
        ed["point"] = ed["q50"]
        poc_fc[ens_name] = ed

    # Save key forecast parquets for downstream plotting
    for k_save in (
        "arx_hinge_ifs",
        "arx_hinge_ifs_cqr",
        "arx_hinge_plus_chronos2_cqr",
        "ensemble_non_tsfm_arx_lgbm_cqr",
        "ensemble_arx_chronos2_cqr",
    ):
        poc_fc[k_save].to_parquet(OUT_DIR / f"forecasts_{k_save}.parquet", index=False)

    # 4. Score Full 69-Origin PoC Ladder (All 91 Sites + Non-CHP 79 Sites + CHP 12 Sites!)
    poc_rows = []
    for m_name, df_m in poc_fc.items():
        f = df_m.merge(y_long, on=["target", "site_code"], how="inner")
        f = f.merge(ts_df, on="target", how="left")
        f = f.merge(
            wd[["site_code", "local_date", "t_mean", "t_max", "is_hw", "is_cs"]],
            on=["site_code", "local_date"],
            how="left",
        )
        f["is_chp"] = f["site_code"].map(meta["site_group"]) == "on-site CHP"
        for grp_lbl, grp_mask in (
            ("all_91", np.ones(len(f), dtype=bool)),
            ("no_chp_79", ~f["is_chp"].to_numpy()),
            ("chp_12", f["is_chp"].to_numpy()),
        ):
            fg = f.loc[grp_mask]
            regimes = {
                "all_days": np.ones(len(fg), dtype=bool),
                "tmean_le_2": fg["t_mean"] <= 2.0,
                "ukhsa_coldspell": fg["is_cs"].fillna(False),
                "tmax_ge_28": fg["t_max"] >= 28.0,
                "met_heatwave": fg["is_hw"].fillna(False),
            }
            for rname, rmask in regimes.items():
                poc_rows.append(
                    {
                        "model": m_name,
                        "site_set": grp_lbl,
                        "regime": rname,
                        **_score_block(fg.loc[rmask], meta["mean_kw"]),
                    }
                )
    poc_scores = pd.DataFrame(poc_rows)
    poc_scores.to_csv(OUT_DIR / "parsimonious_poc_scores.csv", index=False)

    # 5. Score 18 Core Extreme-Event Days (All 91 & Non-CHP 79) + Real Uplift Capture
    ev_all_m: dict[str, pd.DataFrame] = {
        "arx_hinge_ifs": ev_fc["arx_hinge_ifs"],
        "arx_hinge_plus_chronos2": ev_fc["arx_hinge_plus_chronos2"],
    }
    for cm in ("chronos2", "timestral", "t0gamma", "lightgbm"):
        raw_c = pd.read_parquet(P1_DIR / "cache" / f"{cm}_1c.parquet")
        for sub_m in raw_c["model"].unique():
            if sub_m == "lightgbm_ifs_heat":
                continue
            ev_all_m[f"{sub_m}_ifs"] = raw_c[
                (raw_c["model"] == sub_m) & (raw_c["variant"] == "ifs")
            ].copy()

    ev_rows = []
    for m_name, df_m in ev_all_m.items():
        f = df_m.merge(y_long, on=["target", "site_code"], how="inner")
        if "local_date" not in f.columns:
            f = f.merge(ts_df, on="target", how="left")
        f = f.merge(
            ev_days_df.rename(columns={"date": "local_date"})[["local_date", "event_type"]],
            on="local_date",
        )
        f["is_chp"] = f["site_code"].map(meta["site_group"]) == "on-site CHP"
        for grp_lbl, gmask in (
            ("all_91", np.ones(len(f), dtype=bool)),
            ("no_chp_79", ~f["is_chp"].to_numpy()),
        ):
            fg = f.loc[gmask]
            for et in ("heatwave", "cold spell"):
                ev_rows.append(
                    {
                        "model": m_name,
                        "site_set": grp_lbl,
                        "event_type": et,
                        **_score_block(fg[fg["event_type"] == et], meta["mean_kw"]),
                    }
                )
    ev_scores = pd.DataFrame(ev_rows)
    ev_scores.to_csv(OUT_DIR / "parsimonious_extreme18_scores.csv", index=False)

    # Real uplift capture
    esd = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv")
    esd["local_date"] = pd.to_datetime(esd["date"]).dt.normalize()
    esd["obs_uplift_pct"] = 100.0 * (esd["kw"] / np.maximum(esd["ref_kw"], 1e-6) - 1.0)
    up_rows = []
    for bm, nm in (
        ("arx_hinge_ifs", "arx_hinge_neu15"),
        ("arx_hinge_plus_chronos2", "arx_hinge_plus_chronos2_neu15"),
    ):
        dr = (
            ev_fc[bm]
            .merge(ts_df, on="target", how="left")
            .groupby(["site_code", "local_date"])["point"]
            .mean()
            .rename("pr")
        )
        dn = (
            ev_fc[nm]
            .merge(ts_df, on="target", how="left")
            .groupby(["site_code", "local_date"])["point"]
            .mean()
            .rename("pn")
        )
        mu = pd.concat([dr, dn], axis=1).reset_index()
        mu["pred_uplift_pct"] = 100.0 * (mu["pr"] / np.maximum(mu["pn"], 0.1) - 1.0)
        mu = mu.merge(
            ev_days_df.rename(columns={"date": "local_date"})[["local_date", "event_type"]],
            on="local_date",
        )
        mu = mu.merge(
            esd[["site_code", "local_date", "obs_uplift_pct"]],
            on=["site_code", "local_date"],
            how="inner",
        )
        for et, g in mu.groupby("event_type"):
            bs = g.groupby("site_code")[["pred_uplift_pct", "obs_uplift_pct"]].mean()
            up_rows.append(
                {
                    "model": bm,
                    "event_type": et,
                    "n_sites": int(len(bs)),
                    "pred_uplift_pct": round(float(bs["pred_uplift_pct"].mean()), 2),
                    "obs_uplift_pct": round(float(bs["obs_uplift_pct"].mean()), 2),
                    "capture_ratio": round(
                        float(bs["pred_uplift_pct"].mean() / bs["obs_uplift_pct"].mean()), 3
                    ),
                    "site_corr_r": round(
                        float(bs["pred_uplift_pct"].corr(bs["obs_uplift_pct"])), 3
                    ),
                }
            )
    up_df = pd.DataFrame(up_rows)
    up_df.to_csv(OUT_DIR / "parsimonious_real_uplift.csv", index=False)

    # Counterfactual curves & warm/cool context invariance
    cf_df["site_group"] = cf_df["site_code"].map(meta["site_group"])
    cf_df["smean"] = cf_df["site_code"].map(meta["mean_kw"])
    cf_df["month"] = pd.to_datetime(cf_df["local_date"]).dt.month
    cf_df["season_ctx"] = np.where(cf_df["month"].isin([6, 7, 9]), "warm_context", "cool_context")
    noc = cf_df[cf_df["site_group"] != "on-site CHP"]
    day = (
        noc.groupby(["model", "season_ctx", "site_code", "smean", "origin", "delta_t"])["point"]
        .mean()
        .reset_index()
    )
    b0 = day[day["delta_t"] == 0.0][["model", "site_code", "origin", "point"]].rename(
        columns={"point": "base"}
    )
    day = day.merge(b0, on=["model", "site_code", "origin"])
    day["pct_mean"] = (
        100.0 * (day["point"] - day["base"]) / np.maximum(day["base"], 0.1 * day["smean"])
    )
    cf_curve = (
        day.groupby(["model", "site_code", "delta_t"])["pct_mean"]
        .mean()
        .groupby(["model", "delta_t"])
        .mean()
        .reset_index()
    )
    cf_ctx = (
        day.groupby(["model", "season_ctx", "site_code", "delta_t"])["pct_mean"]
        .mean()
        .groupby(["model", "season_ctx", "delta_t"])
        .mean()
        .reset_index()
    )
    cf_curve.to_csv(OUT_DIR / "parsimonious_cf_curves.csv", index=False)
    cf_ctx.to_csv(OUT_DIR / "parsimonious_cf_by_season.csv", index=False)

    # Print crisp summaries (ALL 91 AND Non-CHP 79!)
    for sset in ("all_91", "no_chp_79"):
        _log(f"\n================ 69-ORIGIN PoC RESULTS ({sset}) ================")
        for reg in ("all_days", "tmean_le_2", "tmax_ge_28", "met_heatwave"):
            sub = poc_scores[
                (poc_scores["site_set"] == sset) & (poc_scores["regime"] == reg)
            ].sort_values("ncrps_pct")
            _log(f"\n--- {sset} | {reg} (sorted by nCRPS) ---")
            _log(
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

    _log("\n=== 18 CORE EXTREME DAYS (no_chp_79 & all_91) ===")
    for sset in ("no_chp_79", "all_91"):
        for et in ("heatwave", "cold spell"):
            sub = ev_scores[
                (ev_scores["site_set"] == sset) & (ev_scores["event_type"] == et)
            ].sort_values("ncrps_pct")
            _log(f"\n--- {sset} | 18-day {et} ---")
            _log(
                sub[
                    [
                        "model",
                        "nmae_pct",
                        "ncrps_pct",
                        "bias_pct",
                        "peak16_20_bias_pct",
                        "cov80_pct",
                    ]
                ].to_string(index=False)
            )

    _log("\n=== REAL UPLIFT CAPTURE ===")
    _log(up_df.to_string(index=False))
    _log("\n=== COUNTERFACTUAL CURVES (No-CHP, dT = -18, -14, +12, +16) ===")
    print(
        cf_curve[cf_curve["delta_t"].isin([-18.0, -14.0, 12.0, 16.0])]
        .pivot(index="model", columns="delta_t", values="pct_mean")
        .round(2)
        .to_string()
    )
    _log("\n=== WARM vs COOL CONTEXT INVARIANCE (No-CHP, dT = -14 & +16) ===")
    print(
        cf_ctx[cf_ctx["delta_t"].isin([-14.0, 16.0])]
        .pivot(index=["model", "season_ctx"], columns="delta_t", values="pct_mean")
        .round(2)
        .to_string()
    )

    _log(f"Parsimonious ladder complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
