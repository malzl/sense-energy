"""Paper 1 Focused Forecasting Ladder: Simple -> Principled -> Calibrated.

Incremental, strictly causal ablation on the exact 91 PoC sites (train: 2023-06-01..2025-05-31,
test: 69 PoC origins 2025-06-01..2026-05-08, 18 core 2025/26 extreme-event days, and the exact
6-origin x 9-dT counterfactual temperature sweep):

  Rung 1 (Pure Statistical):  ridge_hinge_ifs
      Hierarchical site x hour piecewise-linear temperature model (HDD14, CDD18, hot24, warm12,
      past-48h heat/cold persistence, wind*cold, holidays) fitted on training log-residuals, paired
      with an exponentially weighted temperature-neutral local slot/day-type profile tracker and
      empirical site-level residual quantiles.
  Rung 2a (Linear-Leaf Tree): lgbm_linear_tree_ifs
      Single-stage LightGBM with linear_tree=True (direct test of piecewise-linear trees).
  Rung 2b (Two-Stage ML):     hinge_plus_lgbm_ifs
      Rung 1 multiplicative weather-adjusted baseline + Quantile LightGBM on log-ratio residuals.
  Rung 3 (+ Conformal CQR):   *_cqr variants (applied to ridge_hinge_ifs, hinge_plus_lgbm_ifs,
      lightgbm_ifs, and timestral_ifs) using strictly causal online temperature-stratified
      (mild vs extreme) scale-normalised conformal calibration.
  Rung 4 (Residual TSFM):     hinge_plus_chronos2_ifs  (GPU 1 only)
      Strips Rung 1's U-shaped temperature response BEFORE feeding 6-week weather-neutral demand
      to univariate Chronos-2, then multiplies back by Rung 1's future temperature multiplier.
      Directly tests (i) whether removing nonlinear temperature cures the 6w regime flip, and
      (ii) whether a TSFM still beats pure statistical/ML Rungs 1-3 once temperature is handled.

Outputs saved to ``code/reports/temperature_response_forecast/ladder/``.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from sense_energy.config import INTERIM_DIR, PROJECT_ROOT, load_config
from sense_energy.experiments import gbm, poc
from sense_energy.experiments.features import Covariates, _holiday_set, build_rows
from sense_energy.experiments.zero_shot import _to_array

warnings.filterwarnings("ignore")

if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
    raise RuntimeError(
        f"Safety abort: run_forecast_ladder.py must run with CUDA_VISIBLE_DEVICES=1 "
        f"(got {os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
    )

P1_DIR = PROJECT_ROOT / "code" / "reports" / "temperature_response_forecast"
OUT_DIR = P1_DIR / "ladder"
POC_DIR = PROJECT_ROOT / "code" / "reports" / "poc"
CONFIG_PATH = "code/configs/experiments/poc.yaml"

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DELTA_TEMPS = (-18.0, -14.0, -10.0, -6.0, 0.0, 4.0, 8.0, 12.0, 16.0)
PEAK_HOURS = (16, 17, 18, 19)
SEED = 20261202


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Rung 1: Hierarchical Site x Hour Piecewise-Linear Temperature Model +
#         Exponentially-Weighted Temperature-Neutral Local Profile Tracker
# --------------------------------------------------------------------------- #


class DynamicHingeModel:
    """Simple, transparent multiplicative statistical model:

        log y(s, t) = log b_neutral(s, t) + f_temp(s, hour(t), weather(s, t)) + e(s, t)

    - f_temp uses piecewise-linear hinges (HDD14, CDD18, T_daymax > 24, T_daymin > 12,
      past-48h heat/cold persistence, wind*cold) + holiday/Christmas effects, fitted on the
      training period with hierarchical Ridge shrinkage toward site-group (inpatient/outpatient/CHP)
      pooled slopes per 3-hour diurnal block (8 smooth blocks over 24 hours).
    - b_neutral(s, t) is an exponentially-weighted 6-week rolling same-slot x day-type
      (weekday vs weekend) mean of temperature-neutralised past demand y_past / exp(f_temp_past),
      strictly causal up to origin_pos.
    - Residual quantiles per site & regime (mild vs extreme) come strictly from training residuals.
    """

    N_BLOCKS = 8  # 3-hour diurnal blocks: 0-2, 3-5, 6-8, 9-11, 12-14, 15-17, 18-20, 21-23
    WEATHER_DIM = 7  # hdd14, cdd18, hot24, warm12, past_heat48, past_cold48, wind_cold

    def __init__(self, panel: poc.Panel, cov: Covariates, site_groups: pd.Series, hol: set):
        self.panel = panel
        self.cov = cov
        self.site_groups = site_groups
        self.hol = hol
        self.sites = panel.sites
        self.site_to_j = {s: j for j, s in enumerate(self.sites)}
        self.beta_site: dict[str, np.ndarray] = {}  # s -> (N_BLOCKS, WEATHER_DIM + 2)
        self.beta_group: dict[str, np.ndarray] = {}
        self.resid_q_mild: dict[str, np.ndarray] = {}
        self.resid_q_ext: dict[str, np.ndarray] = {}
        self.era5_mult: np.ndarray | None = None  # (T, S) multiplicative temp+hol factor on ERA5
        self._precompute_era5_daily()

    def _precompute_era5_daily(self) -> None:
        """Compute causal daily & 48h-past ERA5 temperature aggregates on the (T, S) panel grid."""
        T, S = len(self.panel.index), len(self.sites)  # noqa: F841
        t2m = self.cov.era5["t2m"]  # (T, S)
        wind = self.cov.era5["wind"]

        # Daily max and min per local calendar date (for training ERA5; test future uses IFS!)
        ldates = pd.Series(self.panel.local_date)
        t_df = pd.DataFrame(t2m, columns=self.sites)
        dmax = t_df.groupby(ldates).transform("max").to_numpy(dtype="float32")
        dmin = t_df.groupby(ldates).transform("min").to_numpy(dtype="float32")

        # Causal past-48h rolling mean temperature (shifted by 1 step so strictly past)
        t_past48 = (
            t_df.rolling(96, min_periods=24).mean().shift(1).bfill().to_numpy(dtype="float32")
        )
        self.era5_t2m = t2m.astype("float32")
        self.era5_wind = wind.astype("float32")
        self.era5_dmax = dmax
        self.era5_dmin = dmin
        self.era5_past48 = t_past48
        self.is_hol = np.isin(self.panel.local_date, list(self.hol)).astype("float32")
        local = self.panel.local
        md = local.month.to_numpy() * 100 + local.day.to_numpy()
        self.is_xmas = ((md >= 1224) | (md <= 101)).astype("float32")
        self.block_id = (local.hour.to_numpy() // 3).astype(np.int8)

    @staticmethod
    def _weather_features(
        t2m: np.ndarray,
        dmax: np.ndarray,
        dmin: np.ndarray,
        past48: np.ndarray,
        wind: np.ndarray,
        is_hol: np.ndarray,
        is_xmas: np.ndarray,
    ) -> np.ndarray:
        """Return (N, 9) piecewise-linear weather + holiday design matrix."""
        hdd14 = np.maximum(14.0 - t2m, 0.0)
        cdd18 = np.maximum(t2m - 18.0, 0.0)
        hot24 = np.maximum(dmax - 24.0, 0.0)
        warm12 = np.maximum(dmin - 12.0, 0.0)
        p_heat = np.maximum(past48 - 18.0, 0.0)
        p_cold = np.maximum(14.0 - past48, 0.0)
        wind_c = np.where(t2m < 10.0, np.clip(wind, 0.0, 20.0), 0.0) / 10.0
        return np.column_stack(
            [hdd14, cdd18, hot24, warm12, p_heat, p_cold, wind_c, is_hol, is_xmas]
        ).astype("float64")

    def fit(self, train_start: str, train_end: str) -> None:
        t0 = time.time()
        idx = self.panel.index
        tr_mask = (idx >= pd.Timestamp(train_start, tz="UTC")) & (
            idx <= pd.Timestamp(train_end, tz="UTC") + pd.Timedelta(days=1)
        )
        tr_pos = np.flatnonzero(tr_mask)
        n_feat = self.WEATHER_DIM + 2
        ldates_tr = self.panel.local_date[tr_pos]
        ym_tr = pd.to_datetime(ldates_tr).to_period("M").astype(str).to_numpy()
        tod_tr = self.panel.tod[tr_pos]
        wknd_tr = (self.panel.dow[tr_pos] >= 5).astype(np.int8)
        blk_tr = self.block_id[tr_pos]

        # Fixed-effect within-demeaning key per site: (year-month, weekend, half-hour slot)
        # Absorbs seasonal level shifts & baseline diurnal shape cleanly so temperature hinges are identified
        # strictly from within-month day-to-day weather variation!
        fe_key = (
            pd.Series(ym_tr)
            + "_"
            + pd.Series(wknd_tr).astype(str)
            + "_"
            + pd.Series(tod_tr).astype(str)
        )
        fe_codes, _ = pd.factorize(fe_key)
        n_fe = int(fe_codes.max()) + 1

        # Pass 1: Fit pooled group slopes (inpatient / outpatient / on-site CHP) per 3-hour block
        group_XtX = {
            g: np.zeros((self.N_BLOCKS, n_feat, n_feat))
            for g in ("inpatient", "outpatient", "on-site CHP")
        }
        group_Xty = {
            g: np.zeros((self.N_BLOCKS, n_feat)) for g in ("inpatient", "outpatient", "on-site CHP")
        }
        site_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for j, s in enumerate(self.sites):
            y_s = self.panel.y_raw[s].to_numpy(dtype="float64")[tr_pos]
            ok = np.isfinite(y_s) & (y_s > 0.1)
            if ok.sum() < 500:
                continue
            ly = np.log(y_s[ok])
            X = self._weather_features(
                self.era5_t2m[tr_pos[ok], j],
                self.era5_dmax[tr_pos[ok], j],
                self.era5_dmin[tr_pos[ok], j],
                self.era5_past48[tr_pos[ok], j],
                self.era5_wind[tr_pos[ok], j],
                self.is_hol[tr_pos[ok]],
                self.is_xmas[tr_pos[ok]],
            )
            fc = fe_codes[ok]
            bl = blk_tr[ok]

            # Demean ly and X within (year-month x weekend x half-hour)
            counts = np.bincount(fc, minlength=n_fe).astype("float64")
            safe_c = np.maximum(counts, 1.0)
            ly_mean = np.bincount(fc, weights=ly, minlength=n_fe) / safe_c
            ly_d = ly - ly_mean[fc]
            X_d = np.empty_like(X)
            for k in range(n_feat):
                xm = np.bincount(fc, weights=X[:, k], minlength=n_fe) / safe_c
                X_d[:, k] = X[:, k] - xm[fc]
            # Keep cells with >= 3 observations
            keep_cell = counts[fc] >= 3
            ly_d, X_d, bl = ly_d[keep_cell], X_d[keep_cell], bl[keep_cell]

            XtX = np.zeros((self.N_BLOCKS, n_feat, n_feat))
            Xty = np.zeros((self.N_BLOCKS, n_feat))
            for b in range(self.N_BLOCKS):
                mb = bl == b
                if mb.sum() < 20:
                    continue
                Xb, yb = X_d[mb], ly_d[mb]
                XtX[b] = Xb.T @ Xb
                Xty[b] = Xb.T @ yb
            site_cache[s] = (XtX, Xty)
            grp = str(self.site_groups.get(s, "outpatient"))
            if grp not in group_XtX:
                grp = "outpatient"
            group_XtX[grp] += XtX
            group_Xty[grp] += Xty

        # Solve group prior slopes with mild Ridge (lambda_group = 50.0)
        lam_grp = 50.0 * np.eye(n_feat)
        for grp in group_XtX:
            bg = np.zeros((self.N_BLOCKS, n_feat))
            for b in range(self.N_BLOCKS):
                bg[b] = np.linalg.solve(group_XtX[grp][b] + lam_grp, group_Xty[grp][b])
            self.beta_group[grp] = bg

        # Pass 2: Hierarchical site slopes shrunk toward group prior (lambda_site = 180.0 for weather, 40.0 for hol)
        # Mildly penalises noisy sites toward group average while preserving strong individual cooling/heating sites
        lam_vec = np.array([150.0, 150.0, 120.0, 150.0, 200.0, 200.0, 200.0, 30.0, 30.0])
        lam_mat = np.diag(lam_vec)
        for s in self.sites:
            grp = str(self.site_groups.get(s, "outpatient"))
            if grp not in self.beta_group:
                grp = "outpatient"
            prior = self.beta_group[grp]
            if s not in site_cache:
                self.beta_site[s] = prior.copy()
                continue
            XtX, Xty = site_cache[s]
            bs = np.zeros((self.N_BLOCKS, n_feat))
            for b in range(self.N_BLOCKS):
                # Ridge shrinkage toward prior: (XtX + Lambda) beta = Xty + Lambda prior
                bs[b] = np.linalg.solve(XtX[b] + lam_mat, Xty[b] + lam_mat @ prior[b])
            # Mild smoothing across adjacent 3-hour diurnal blocks (circular) for clean diurnal transitions
            bs_smooth = 0.70 * bs + 0.15 * np.roll(bs, 1, axis=0) + 0.15 * np.roll(bs, -1, axis=0)
            self.beta_site[s] = bs_smooth

        # Precompute full (T, S) ERA5 multiplicative weather+holiday factor for fast causal baseline neutralisation
        T, S = len(self.panel.index), len(self.sites)
        mult = np.ones((T, S), dtype="float32")
        for j, s in enumerate(self.sites):
            X_all = self._weather_features(
                self.era5_t2m[:, j],
                self.era5_dmax[:, j],
                self.era5_dmin[:, j],
                self.era5_past48[:, j],
                self.era5_wind[:, j],
                self.is_hol,
                self.is_xmas,
            )
            bs = self.beta_site[s]
            eff = np.einsum("ij,ij->i", X_all, bs[self.block_id])
            eff = np.clip(eff, -1.2, 1.2)
            mult[:, j] = np.exp(eff).astype("float32")
        self.era5_mult = mult

        # Pass 3: Estimate empirical training log-residual quantiles per site (mild vs extreme)
        # Using weekly stride across the last 365 days of training for realistic day-ahead error distribution
        cal_origins = poc.make_origins(
            self.panel,
            {"timezone": "Europe/London", "issue_time_local": "16:30", "data_lag_periods": 0},
            str((pd.Timestamp(train_end) - pd.Timedelta(days=360)).date()),
            train_end,
            stride_days=3,
        )
        res_mild: dict[str, list[np.ndarray]] = {s: [] for s in self.sites}
        res_ext: dict[str, list[np.ndarray]] = {s: [] for s in self.sites}
        for o in cal_origins:
            tp = o.target_pos
            for j, s in enumerate(self.sites):
                y_obs = self.panel.y_raw[s].to_numpy(dtype="float64")[tp]
                if np.isnan(y_obs).all():
                    continue
                pred = self.predict_point_single(o, j, s, weather="era5")
                ok = np.isfinite(y_obs) & (y_obs > 0.1) & (pred > 0.1)
                if not ok.any():
                    continue
                lr = np.log(y_obs[ok] / pred[ok])
                t_day_mean = float(np.nanmean(self.era5_t2m[tp, j]))
                t_day_max = float(np.nanmax(self.era5_t2m[tp, j]))
                if (t_day_mean <= 4.0) or (t_day_max >= 24.0):
                    res_ext[s].append(lr)
                else:
                    res_mild[s].append(lr)

        # Fallback pooled quantiles if a site had few extreme days in training
        all_m = np.concatenate([x for lst in res_mild.values() for x in lst])
        all_e = np.concatenate([x for lst in res_ext.values() for x in lst])
        pool_qm = np.quantile(all_m, QUANTILES)
        pool_qe = np.quantile(all_e, QUANTILES)
        for s in self.sites:
            am = np.concatenate(res_mild[s]) if res_mild[s] else all_m
            ae = np.concatenate(res_ext[s]) if res_ext[s] else all_e
            self.resid_q_mild[s] = np.quantile(am, QUANTILES) if len(am) >= 48 else pool_qm
            # Blend site extreme residuals with pooled if < 96 extreme half-hours
            w_s = min(1.0, len(ae) / 144.0)
            qe_s = np.quantile(ae, QUANTILES) if len(ae) >= 24 else pool_qe
            self.resid_q_ext[s] = w_s * qe_s + (1.0 - w_s) * pool_qe

        _log(
            f"DynamicHingeModel fit complete in {time.time() - t0:.1f}s (91 sites, 8 diurnal blocks)."
        )

    def neutral_baseline(
        self, o: poc.Origin, j: int, s: str, weeks: int = 6, decay: float = 0.65
    ) -> np.ndarray:
        """Strictly causal exponentially-weighted 6-week temperature-neutral same-slot & day-type baseline."""
        y_imp = self.panel.y_imp[s].to_numpy(dtype="float64")
        mult = self.era5_mult[:, j]
        tp = o.target_pos
        op = o.origin_pos
        target_wknd = int(self.panel.dow[tp[0]] >= 5)

        # Gather same-slot weather-neutral demand from up to 6 weeks back (weekday matches recent weekdays,
        # weekend matches recent weekends so Monday-Friday adapts quickly to abrupt level shifts!)
        n = len(tp)
        if target_wknd == 0:
            # Recent non-holiday weekdays strictly <= op (up to 15 most recent weekdays = 3 weeks, exponential decay)
            days_back = np.arange(1, 36)
            valid_profiles = []
            weights = []
            for d_off in days_back:
                src = tp - 48 * d_off
                if src[0] < 0 or src[-1] > op:
                    continue
                if (
                    self.panel.dow[src[0]] >= 5
                    or self.is_hol[src[0]] > 0.5
                    or self.is_xmas[src[0]] > 0.5
                ):
                    continue
                vals = y_imp[src] / np.maximum(mult[src], 0.25)
                if np.isfinite(vals).mean() < 0.8:
                    continue
                # Extra weight for exact same day-of-week (e.g. Tuesday-to-Tuesday), fast decay across days
                same_dow = 1.5 if self.panel.dow[src[0]] == self.panel.dow[tp[0]] else 1.0
                w = same_dow * (0.85 ** (d_off / 2.0))
                valid_profiles.append(vals)
                weights.append(w)
                if len(valid_profiles) >= 15:
                    break
        else:
            valid_profiles = []
            weights = []
            for w_k in range(1, weeks + 1):
                src = tp - 336 * w_k
                if src[0] < 0 or src[-1] > op:
                    continue
                if self.is_hol[src[0]] > 0.5 or self.is_xmas[src[0]] > 0.5:
                    continue
                vals = y_imp[src] / np.maximum(mult[src], 0.25)
                if np.isfinite(vals).mean() < 0.8:
                    continue
                valid_profiles.append(vals)
                weights.append(decay ** (w_k - 1))

        if not valid_profiles:
            # Fallback: recent 7-day weather-neutral level
            win = np.arange(max(0, op - 335), op + 1)
            lev = float(np.nanmedian(y_imp[win] / np.maximum(mult[win], 0.25)))
            return np.full(n, max(lev, 0.1), dtype="float64")

        P = np.stack(valid_profiles, axis=0)  # (K, n)
        W = np.asarray(weights, dtype="float64")[:, None]
        ok = np.isfinite(P)
        num = np.where(ok, P * W, 0.0).sum(axis=0)
        den = np.where(ok, W, 0.0).sum(axis=0)
        base = np.where(den > 0, num / np.maximum(den, 1e-9), np.nanmedian(P))
        # Short-horizon level anchoring: blend 25% of last-24h weather-neutral level ratio for fast plant-shift tracking
        win24 = np.arange(max(0, op - 47), op + 1)
        win7d = np.arange(max(0, op - 335), op + 1)
        m24 = float(np.nanmean(y_imp[win24] / np.maximum(mult[win24], 0.25)))
        m7d = float(np.nanmean(y_imp[win7d] / np.maximum(mult[win7d], 0.25)))
        if np.isfinite(m24) and np.isfinite(m7d) and m7d > 1.0:
            ratio = float(np.clip(m24 / m7d, 0.65, 1.50))
            base = base * (0.75 + 0.25 * ratio)
        return np.maximum(base, 0.1)

    def future_weather_mult(
        self,
        o: poc.Origin,
        j: int,
        s: str,
        weather: str = "ifs",
        delta_t: float = 0.0,
        neutral_15c: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Compute exp(f_temp) for target day using operational IFS (or ERA5), with optional counterfactual shift."""
        tp = o.target_pos
        op = o.origin_pos
        n = len(tp)
        if weather == "ifs":
            blk = self.cov.ifs_block(s, o, self.panel.index[tp].asi8)
            t2m = blk["f_t2m_mean"].astype("float64")
            wind = blk["f_wind_mean"].astype("float64")
            back = np.clip(
                tp - 48 * np.ceil((tp - op) / 48.0).astype(int), 0, len(self.panel.index) - 1
            )
            bad_t = ~np.isfinite(t2m)
            if bad_t.any():
                t2m[bad_t] = self.era5_t2m[back, j][bad_t]
            bad_w = ~np.isfinite(wind)
            if bad_w.any():
                wind[bad_w] = self.era5_wind[back, j][bad_w]
        else:
            t2m = self.era5_t2m[tp, j].astype("float64").copy()
            wind = self.era5_wind[tp, j].astype("float64").copy()

        if neutral_15c:
            shift = 15.0 - float(np.nanmean(t2m))
            t2m = t2m + shift
        elif delta_t != 0.0:
            t2m = t2m + float(delta_t)

        dmax = np.full(n, float(np.nanmax(t2m)), dtype="float64")
        dmin = np.full(n, float(np.nanmin(t2m)), dtype="float64")
        # Strictly causal past-48h temperature ending at origin_pos (fixed across counterfactual shifts)
        p48_val = float(np.nanmean(self.era5_t2m[max(0, op - 95) : op + 1, j]))
        past48 = np.full(n, p48_val, dtype="float64")
        X = self._weather_features(t2m, dmax, dmin, past48, wind, self.is_hol[tp], self.is_xmas[tp])
        bs = self.beta_site[s]
        eff = np.clip(np.einsum("ij,ij->i", X, bs[self.block_id[tp]]), -1.2, 1.2)
        return np.exp(eff), float(np.nanmean(t2m)), float(np.nanmax(t2m))

    def predict_point_single(
        self,
        o: poc.Origin,
        j: int,
        s: str,
        weather: str = "ifs",
        delta_t: float = 0.0,
        neutral_15c: bool = False,
    ) -> np.ndarray:
        base = self.neutral_baseline(o, j, s)
        mult, _, _ = self.future_weather_mult(
            o, j, s, weather=weather, delta_t=delta_t, neutral_15c=neutral_15c
        )
        return base * mult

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
            tp = o.target_pos  # noqa: F841
            for j, s in enumerate(self.sites):
                base = self.neutral_baseline(o, j, s)
                mult, t_mean, t_max = self.future_weather_mult(
                    o, j, s, weather=weather, delta_t=delta_t, neutral_15c=neutral_15c
                )
                pt = base * mult
                rq = (
                    self.resid_q_ext[s]
                    if ((t_mean <= 4.0) or (t_max >= 24.0))
                    else self.resid_q_mild[s]
                )
                Q = np.sort(pt[:, None] * np.exp(rq[None, :]), axis=1)
                f = poc.forecast_frame(
                    model_label, s, o, self.panel, QUANTILES, Q, Q[:, QUANTILES.index(0.5)]
                )
                f["f_t2m_daymean"] = np.float32(t_mean)
                f["f_t2m_daymax"] = np.float32(t_max)
                f["stage1_base"] = base.astype("float32")
                f["stage1_mult"] = mult.astype("float32")
                frames.append(f)
        return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Rung 2a (linear_tree LightGBM) & Rung 2b (Two-Stage Hinge + Residual LightGBM)
# --------------------------------------------------------------------------- #


def _probit_grid(preds_dict: dict[float, np.ndarray]) -> np.ndarray:
    fit_q = [0.1, 0.5, 0.9]
    fitted = np.sort(np.stack([preds_dict[a] for a in fit_q], axis=1), axis=1)
    z_fit = norm.ppf(fit_q)
    z_out = norm.ppf(QUANTILES)
    return np.stack([np.interp(z_out, z_fit, row) for row in fitted])


def fit_lgbm_linear_tree(
    panel: poc.Panel, config: dict[str, Any], cov: Covariates, hol: set
) -> tuple[dict[float, Any], list[str]]:
    """Rung 2a: Direct single-stage LightGBM with linear_tree=True (piecewise-linear leaves)."""
    params = config["lightgbm"]  # noqa: F841
    train_origins = poc.make_origins(panel, config, config["train_start"], config["train_end"], 2)
    train = build_rows(panel, train_origins, cov, "ifs", hol, heat=False).dropna(subset=["y"])
    cutoff = train["origin"].max() - pd.Timedelta(days=60)
    fit, val = train[train["origin"] <= cutoff], train[train["origin"] > cutoff]
    features = [c for c in train.columns if c not in gbm.NON_FEATURES]
    models = {}
    for a in (0.1, 0.5, 0.9):
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=a,
            linear_tree=True,
            linear_lambda=1.0,
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=300,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=16,
            verbose=-1,
            random_state=SEED,
        )
        m.fit(
            fit[features],
            fit["y"].to_numpy(),
            eval_set=[(val[features], val["y"].to_numpy())],
            categorical_feature=[c for c in features if str(fit[c].dtype) == "category"],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        models[a] = m
        _log(f"  lgbm_linear_tree q{int(a * 100):02d} best_iter={m.best_iteration_}")
    return models, features


def predict_lgbm_table(
    models: dict[float, Any],
    features: list[str],
    panel: poc.Panel,
    origins: list[poc.Origin],
    cov: Covariates,
    hol: set,
    model_label: str,
    delta_t: float = 0.0,
    neutral_15c: bool = False,
) -> pd.DataFrame:
    test = build_rows(panel, origins, cov, "ifs", hol, with_target=False, heat=False)
    if neutral_15c:
        day_m = test.groupby(["origin", "site_code"], observed=True)["f_t2m_mean"].transform("mean")
        shift = (15.0 - day_m).astype("float32")
    else:
        shift = np.float32(delta_t)
    for c in ("f_t2m_ctrl", "f_t2m_mean", "f_t2m_daymean"):
        if c in test.columns:
            test[c] = (test[c] + shift).astype("float32")
    if "f_d2m_mean" in test.columns and "f_t2m_mean" in test.columns:
        test["f_d2m_mean"] = np.minimum(test["f_d2m_mean"] + shift, test["f_t2m_mean"]).astype(
            "float32"
        )

    scale = test["scale"].to_numpy(dtype=float)
    preds = {
        a: np.maximum(models[a].predict(test[features]) * scale, 0.05) for a in (0.1, 0.5, 0.9)
    }
    grid = _probit_grid(preds)
    test = test.assign(**{f"_q{i}": grid[:, i] for i in range(len(QUANTILES))})
    by_key = {(o.origin_time, s): (o, s) for o in origins for s in panel.sites}
    frames = []
    for (ot, s), blk in test.groupby(["origin", "site_code"], observed=True, sort=False):
        o, _ = by_key[(ot, s)]
        q = blk[[f"_q{i}" for i in range(len(QUANTILES))]].to_numpy()
        frames.append(
            poc.forecast_frame(model_label, s, o, panel, QUANTILES, q, q[:, QUANTILES.index(0.5)])
        )
    return pd.concat(frames, ignore_index=True)


def fit_two_stage_residual_lgbm(
    hinge: DynamicHingeModel, panel: poc.Panel, config: dict[str, Any], cov: Covariates, hol: set
) -> tuple[dict[float, Any], list[str]]:
    """Rung 2b: Stage 1 DynamicHingeModel + Stage 2 Quantile LightGBM on log-ratio residuals log(y / y_hat1)."""
    t0 = time.time()
    train_origins = poc.make_origins(panel, config, config["train_start"], config["train_end"], 2)
    train = build_rows(panel, train_origins, cov, "ifs", hol, heat=False).dropna(subset=["y"])

    # Compute Stage-1 predictions on every training (origin, site) row
    s1_df = hinge.predict_origins(train_origins, "stage1", weather="ifs")[
        ["site_code", "origin", "target", "point"]
    ].rename(columns={"point": "s1_pred"})
    train = train.merge(s1_df, on=["site_code", "origin", "target"], how="inner")
    for c_cat in ("site_code", "organisation_type", "gsp_group"):
        if c_cat in train.columns:
            train[c_cat] = train[c_cat].astype("category")
    y_actual = train["y"].to_numpy(dtype=float) * train["scale"].to_numpy(dtype=float)
    s1_pred = train["s1_pred"].to_numpy(dtype=float)
    ok = (y_actual > 0.1) & (s1_pred > 0.1)
    train = train.loc[ok].copy()
    # Target: clipped log-ratio residual (keeps outliers from skewing trees)
    train["y_res"] = np.clip(np.log(y_actual[ok] / s1_pred[ok]), -0.8, 0.8)

    # IMPORTANT: Drop raw temperature columns from Stage 2 so trees CANNOT re-introduce tail clamping
    # or fight Stage 1's unbounded linear temperature extrapolation! Keep calendar, lags, price, NESO, wind, spread!
    drop_temp = {"f_t2m_ctrl", "f_t2m_mean", "f_t2m_daymean", "f_d2m_mean"}
    drop_all = gbm.NON_FEATURES | {"s1_pred", "y_res"} | drop_temp
    features = [c for c in train.columns if c not in drop_all]

    cutoff = train["origin"].max() - pd.Timedelta(days=60)
    fit, val = train[train["origin"] <= cutoff], train[train["origin"] > cutoff]
    models = {}
    for a in (0.1, 0.5, 0.9):
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=a,
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            n_jobs=16,
            verbose=-1,
            random_state=SEED,
        )
        m.fit(
            fit[features],
            fit["y_res"].to_numpy(),
            eval_set=[(val[features], val["y_res"].to_numpy())],
            categorical_feature=[c for c in features if str(fit[c].dtype) == "category"],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        models[a] = m
        _log(f"  hinge_plus_lgbm q{int(a * 100):02d} best_iter={m.best_iteration_}")
    _log(
        f"Rung 2b (hinge_plus_lgbm) trained in {time.time() - t0:.1f}s ({len(features)} non-temp residual features)."
    )
    return models, features


def predict_two_stage_lgbm(
    hinge: DynamicHingeModel,
    models: dict[float, Any],
    features: list[str],
    panel: poc.Panel,
    origins: list[poc.Origin],
    cov: Covariates,
    hol: set,
    model_label: str,
    weather: str = "ifs",
    delta_t: float = 0.0,
    neutral_15c: bool = False,
) -> pd.DataFrame:
    s1 = hinge.predict_origins(
        origins, model_label, weather=weather, delta_t=delta_t, neutral_15c=neutral_15c
    )
    test = build_rows(panel, origins, cov, "ifs", hol, with_target=False, heat=False)
    m = test.merge(
        s1[["site_code", "origin", "target", "point", "f_t2m_daymean", "f_t2m_daymax"]].rename(
            columns={"point": "s1_pred", "f_t2m_daymean": "s1_tmean", "f_t2m_daymax": "s1_tmax"}
        ),
        on=["site_code", "origin", "target"],
        how="inner",
    )
    for c_cat in ("site_code", "organisation_type", "gsp_group"):
        if c_cat in m.columns:
            m[c_cat] = m[c_cat].astype("category")
    s1_p = m["s1_pred"].to_numpy(dtype=float)
    preds = {
        a: s1_p * np.exp(np.clip(models[a].predict(m[features]), -0.8, 0.8))
        for a in (0.1, 0.5, 0.9)
    }
    grid = _probit_grid(preds)
    m = m.assign(**{f"_q{i}": grid[:, i] for i in range(len(QUANTILES))})
    by_key = {(o.origin_time, s): (o, s) for o in origins for s in panel.sites}
    frames = []
    for (ot, s), blk in m.groupby(["origin", "site_code"], observed=True, sort=False):
        o, _ = by_key[(ot, s)]
        q = blk[[f"_q{i}" for i in range(len(QUANTILES))]].to_numpy()
        f = poc.forecast_frame(model_label, s, o, panel, QUANTILES, q, q[:, QUANTILES.index(0.5)])
        f["f_t2m_daymean"] = blk["s1_tmean"].to_numpy(dtype="float32")
        f["f_t2m_daymax"] = blk["s1_tmax"].to_numpy(dtype="float32")
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Rung 3: Strictly Causal Online Temperature-Stratified Conformal Calibration (CQR)
# --------------------------------------------------------------------------- #


def apply_causal_regime_cqr(
    fc_df: pd.DataFrame,
    panel: poc.Panel,
    wd_daily: pd.DataFrame,
    model_out: str,
    alpha: float = 0.20,
    window_origins: int = 24,
) -> pd.DataFrame:
    """Strictly causal rolling scale-normalised Conformalized Quantile Regression stratified by
    mild vs extreme temperature regime (T_mean <= 4 C or T_max >= 24 C).

    For every test origin o_t, uses ONLY completed past origins o_k < o_t (no future leakage!)
    to compute the (1 - alpha) quantile of normalised nonconformity score:
        s_i = max(q10_i - y_i, y_i - q90_i) / max(q90_i - q10_i, 0.05 * site_mean)
    separately in mild and extreme regimes, and rescales the quantile fan smoothly around q50.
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
    ts_df = pd.DataFrame({"target": panel.index, "_ldate": pd.to_datetime(panel.local_date)})
    df = df.merge(y_long, on=["target", "site_code"], how="left")
    df = df.merge(ts_df, on="target", how="left")
    if "f_t2m_daymean" not in df.columns:
        df = df.merge(
            wd_daily[["site_code", "_ldate", "t_mean", "t_max"]],
            on=["site_code", "_ldate"],
            how="left",
        )
        df["_is_ext"] = (df["t_mean"] <= 4.0) | (df["t_max"] >= 24.0)
    else:
        df["_is_ext"] = (df["f_t2m_daymean"] <= 4.0) | (df["f_t2m_daymax"] >= 24.0)

    site_means = {s: float(panel.y_raw[s].mean()) for s in panel.sites}
    smean_arr = df["site_code"].map(site_means).to_numpy(dtype=float)

    origins_sorted = sorted(df["origin"].unique())
    q_cols = [f"q{int(q * 100):02d}" for q in QUANTILES]
    Q_all = df[q_cols].to_numpy(dtype=float).copy()
    y_all = df["_y"].to_numpy(dtype=float)
    ext_all = df["_is_ext"].fillna(False).to_numpy(dtype=bool)
    orig_arr = df["origin"].to_numpy()

    hist_scores_mild: list[np.ndarray] = []
    hist_scores_ext: list[np.ndarray] = []

    for o_t in origins_sorted:
        mask_o = orig_arr == o_t
        q10 = Q_all[mask_o, 0]
        q50 = Q_all[mask_o, 4]
        q90 = Q_all[mask_o, 8]
        w80 = np.maximum(q90 - q10, 0.05 * smean_arr[mask_o])
        ext_o = ext_all[mask_o]

        # Strictly past scores only!
        s_mild = (
            np.concatenate(hist_scores_mild[-window_origins:]) if hist_scores_mild else np.array([])
        )
        s_ext = (
            np.concatenate(hist_scores_ext[-window_origins:]) if hist_scores_ext else np.array([])
        )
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
        # Blend extreme regime quantile with overall when few extreme origins have occurred yet
        if len(s_ext) >= 100:
            w_e = min(1.0, len(s_ext) / 600.0)
            tau_e = w_e * float(np.quantile(s_ext, 1.0 - alpha)) + (1.0 - w_e) * tau_m
        else:
            tau_e = tau_m

        # Multiplicative fan stretch factor: new_halfwidth = old_halfwidth + tau * w80 -> factor = 1 + 2 * tau
        # Clipped safely to [0.55, 2.2] so intervals never collapse or explode
        fac_m = float(np.clip(1.0 + 2.0 * tau_m, 0.55, 2.2))
        fac_e = float(np.clip(1.0 + 2.0 * tau_e, 0.55, 2.2))
        fac = np.where(ext_o, fac_e, fac_m)[:, None]

        Q_new = q50[:, None] + fac * (Q_all[mask_o] - q50[:, None])
        Q_new = np.maximum(np.sort(Q_new, axis=1), 0.0)
        Q_all[mask_o] = Q_new

        # After predicting o_t, observe o_t's ground truth and append to history for FUTURE origins o_{t+1..}
        y_o = y_all[mask_o]
        ok = np.isfinite(y_o)
        if ok.any():
            sc = np.maximum(q10[ok] - y_o[ok], y_o[ok] - q90[ok]) / w80[ok]
            eo = ext_o[ok]
            if (~eo).any():
                hist_scores_mild.append(sc[~eo])
            if eo.any():
                hist_scores_ext.append(sc[eo])

    for k, col in enumerate(q_cols):
        df[col] = Q_all[:, k].astype("float32")
    df["point"] = Q_all[:, 4].astype("float32")
    drop_tmp = [c for c in ("_y", "_ldate", "_is_ext", "t_mean", "t_max") if c in df.columns]
    return df.drop(columns=drop_tmp)


# --------------------------------------------------------------------------- #
# Rung 4: Two-Stage Temperature-Residualised Chronos-2 (GPU 1)
# --------------------------------------------------------------------------- #


def run_hinge_plus_chronos2(
    hinge: DynamicHingeModel,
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
    """Feed temperature-neutralised 6-week demand (y_imp / exp(f_temp_past)) into univariate Chronos-2,
    then multiply predicted neutral quantiles by Rung 1's future exp(f_temp_future)."""
    import torch

    L = int(config["context_periods"])
    H = int(max(o.target_pos[-1] - o.origin_pos for o in origins))
    keys, rows, mults, tm_list, tx_list = [], [], [], [], []
    for o in origins:
        for j, s in enumerate(panel.sites):
            y_imp = panel.y_imp[s].to_numpy(dtype="float64")
            m_past = hinge.era5_mult[:, j]
            y_neu = y_imp / np.maximum(m_past, 0.25)
            ctx = y_neu[max(0, o.origin_pos - L + 1) : o.origin_pos + 1]
            if len(ctx) < L:
                ctx = np.concatenate([np.full(L - len(ctx), np.nan), ctx])
            rows.append(poc._fill(ctx).astype("float32"))
            fm, t_mean, t_max = hinge.future_weather_mult(
                o, j, s, weather=weather, delta_t=delta_t, neutral_15c=neutral_15c
            )
            keys.append((o, s))
            mults.append(fm)
            tm_list.append(t_mean)
            tx_list.append(t_max)

    X = np.stack(rows)
    qs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(X), batch_size):
            batch = torch.tensor(X[start : start + batch_size]).unsqueeze(1)
            q, _ = pipe.predict_quantiles(batch, prediction_length=H, quantile_levels=QUANTILES)
            qs.append(_to_array(q, torch))
    Q_all = np.concatenate(qs, axis=0)  # (N, H, 9)

    frames = []
    for i, (o, s) in enumerate(keys):
        steps = o.target_pos - o.origin_pos - 1
        q_neu = np.sort(Q_all[i, steps, :], axis=1)
        q_out = np.maximum(q_neu * mults[i][:, None], 0.0)
        f = poc.forecast_frame(
            model_label, s, o, panel, QUANTILES, q_out, q_out[:, QUANTILES.index(0.5)]
        )
        f["f_t2m_daymean"] = np.float32(tm_list[i])
        f["f_t2m_daymax"] = np.float32(tx_list[i])
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Scoring Helpers (exact same definitions as Phase 1A / 1B / 1C)
# --------------------------------------------------------------------------- #


def _score_block(df: pd.DataFrame, site_means: pd.Series) -> dict[str, Any]:
    if df.empty:
        return {"n_rows": 0}
    y = df["y"].to_numpy(dtype=float)
    p = df["point"].to_numpy(dtype=float)
    err = p - y
    abs_err = np.abs(err)
    q_cols = [f"q{int(q * 100):02d}" for q in QUANTILES]
    if all(c in df.columns for c in q_cols):
        Q = df[q_cols].to_numpy(dtype=float)
        taus = np.asarray(QUANTILES, dtype=float)[None, :]
        q10_v, q90_v = Q[:, 0], Q[:, -1]
    else:
        # Probit-interpolate [q10, q50, q90] onto 9 quantiles (exact PoC LightGBM convention)
        Q3 = np.sort(df[["q10", "q50", "q90"]].to_numpy(dtype=float), axis=1)
        z3, z9 = norm.ppf([0.1, 0.5, 0.9]), norm.ppf(QUANTILES)
        Q = np.stack([np.interp(z9, z3, row) for row in Q3])
        taus = np.asarray(QUANTILES, dtype=float)[None, :]
        q10_v, q90_v = Q3[:, 0], Q3[:, 2]
    d = y[:, None] - Q
    crps_row = 2.0 * np.maximum(taus * d, (taus - 1.0) * d).mean(axis=1)
    cov80_row = ((y >= q10_v) & (y <= q90_v)).astype(float)
    w80_row = q90_v - q10_v

    y_sum = max(float(np.sum(np.abs(y))), 1e-9)
    pk = df["local_hour"].isin(PEAK_HOURS).to_numpy()
    pk_y = max(float(np.sum(np.abs(y[pk]))), 1e-9) if pk.any() else 1.0
    return {
        "n_rows": int(len(df)),
        "nmae_pct": round(100.0 * float(np.sum(abs_err)) / y_sum, 3),
        "bias_pct": round(100.0 * float(np.sum(err)) / y_sum, 3),
        "ncrps_pct": round(100.0 * float(np.sum(crps_row)) / y_sum, 3),
        "cov80_pct": round(100.0 * float(np.mean(cov80_row)), 2),
        "width80_pct": round(100.0 * float(np.sum(w80_row)) / y_sum, 3),
        "peak16_20_nmae_pct": round(100.0 * float(np.sum(abs_err[pk])) / pk_y, 3)
        if pk.any()
        else np.nan,
        "peak16_20_bias_pct": round(100.0 * float(np.sum(err[pk])) / pk_y, 3)
        if pk.any()
        else np.nan,
        "peak16_20_cov80_pct": round(100.0 * float(np.mean(cov80_row[pk])), 2)
        if pk.any()
        else np.nan,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_config(CONFIG_PATH)
    panel = poc.load_panel(config)
    cov = Covariates(config, panel)
    hol = _holiday_set(range(2020, 2028))
    meta = pd.read_csv(P1_DIR / "site_metadata_91.csv").set_index("site_code")
    site_groups = meta["site_group"]
    site_means = meta["mean_kw"]

    # Origins: (1) Exact 69 PoC test origins, (2) Exact 18 core 2025/26 extreme event days, (3) Exact 6 neutral origins
    poc_origins = poc.make_origins(
        panel, config, config["test_start"], config["test_end"], int(config["origin_stride_days"])
    )
    from run_tsfm_temp_response import select_extreme_event_origins, select_neutral_origins

    ev_origins, ev_days_df = select_extreme_event_origins(panel, config)
    neu_origins = select_neutral_origins(panel, config, n_origins=6)

    # Weather & actuals for scoring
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

    # ------------------------------------------------------------------ #
    # 1. Fit (or load cached) Rung 1, Rung 2a, Rung 2b
    # ------------------------------------------------------------------ #
    import joblib

    cache_dir = OUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    _log("=== Rung 1: Fitting DynamicHingeModel (pure statistical) ===")
    hinge = DynamicHingeModel(panel, cov, site_groups, hol)
    hinge.fit(config["train_start"], config["train_end"])

    lt_cache = cache_dir / "lgbm_linear_tree.joblib"
    if lt_cache.exists():
        lt_models, lt_feats = joblib.load(lt_cache)
        _log("Loaded cached Rung 2a (lgbm_linear_tree_ifs).")
    else:
        _log("=== Rung 2a: Fitting lgbm_linear_tree_ifs (piecewise-linear tree) ===")
        lt_models, lt_feats = fit_lgbm_linear_tree(panel, config, cov, hol)
        joblib.dump((lt_models, lt_feats), lt_cache)

    r2_cache = cache_dir / "hinge_plus_lgbm.joblib"
    if r2_cache.exists():
        r2_models, r2_feats = joblib.load(r2_cache)
        _log("Loaded cached Rung 2b (hinge_plus_lgbm_ifs).")
    else:
        _log(
            "=== Rung 2b: Fitting hinge_plus_lgbm_ifs (Stage 1 Hinge + Stage 2 Residual LightGBM) ==="
        )
        r2_models, r2_feats = fit_two_stage_residual_lgbm(hinge, panel, config, cov, hol)
        joblib.dump((r2_models, r2_feats), r2_cache)

    # ------------------------------------------------------------------ #
    # 2. Generate PoC (69 origins) & Extreme Event (18 days) Forecasts for All Rungs
    # ------------------------------------------------------------------ #
    _log("Generating 69-origin PoC and 18-day extreme-event forecasts for Rungs 1, 2a, 2b, 3, 4...")
    poc_fc: dict[str, pd.DataFrame] = {}
    ev_fc: dict[str, pd.DataFrame] = {}

    poc_fc["ridge_hinge_ifs"] = hinge.predict_origins(poc_origins, "ridge_hinge_ifs", weather="ifs")
    ev_fc["ridge_hinge_ifs"] = hinge.predict_origins(ev_origins, "ridge_hinge_ifs", weather="ifs")
    ev_fc["ridge_hinge_neutral15"] = hinge.predict_origins(
        ev_origins, "ridge_hinge_ifs", weather="ifs", neutral_15c=True
    )

    poc_fc["lgbm_linear_tree_ifs"] = predict_lgbm_table(
        lt_models, lt_feats, panel, poc_origins, cov, hol, "lgbm_linear_tree_ifs"
    )
    ev_fc["lgbm_linear_tree_ifs"] = predict_lgbm_table(
        lt_models, lt_feats, panel, ev_origins, cov, hol, "lgbm_linear_tree_ifs"
    )

    poc_fc["hinge_plus_lgbm_ifs"] = predict_two_stage_lgbm(
        hinge, r2_models, r2_feats, panel, poc_origins, cov, hol, "hinge_plus_lgbm_ifs"
    )
    ev_fc["hinge_plus_lgbm_ifs"] = predict_two_stage_lgbm(
        hinge, r2_models, r2_feats, panel, ev_origins, cov, hol, "hinge_plus_lgbm_ifs"
    )
    ev_fc["hinge_plus_lgbm_neutral15"] = predict_two_stage_lgbm(
        hinge,
        r2_models,
        r2_feats,
        panel,
        ev_origins,
        cov,
        hol,
        "hinge_plus_lgbm_ifs",
        neutral_15c=True,
    )

    # Rung 4: Hinge + Residual Chronos-2 on GPU 1
    _log("=== Rung 4: Running hinge_plus_chronos2_ifs on GPU 1 ===")
    import torch

    from sense_energy.models.foundation import load_chronos2

    pipe = load_chronos2("cuda:0")
    poc_fc["hinge_plus_chronos2_ifs"] = run_hinge_plus_chronos2(
        hinge, panel, poc_origins, config, "hinge_plus_chronos2_ifs", pipe, weather="ifs"
    )
    ev_fc["hinge_plus_chronos2_ifs"] = run_hinge_plus_chronos2(
        hinge, panel, ev_origins, config, "hinge_plus_chronos2_ifs", pipe, weather="ifs"
    )
    ev_fc["hinge_plus_chronos2_neutral15"] = run_hinge_plus_chronos2(
        hinge,
        panel,
        ev_origins,
        config,
        "hinge_plus_chronos2_ifs",
        pipe,
        weather="ifs",
        neutral_15c=True,
    )

    # Also run Counterfactual Sweep (6 neutral origins x 9 dT) for Rung 1, Rung 2a, Rung 2b, Rung 4!
    _log("Running counterfactual sweep (6 neutral origins x 9 dT) for Rungs 1, 2a, 2b, 4...")
    cf_parts = []
    for dt in DELTA_TEMPS:
        for lbl, df_dt in (  # noqa: B007
            (
                "ridge_hinge_ifs",
                hinge.predict_origins(neu_origins, "ridge_hinge_ifs", weather="era5", delta_t=dt),
            ),
            (
                "lgbm_linear_tree_ifs",
                predict_lgbm_table(
                    lt_models,
                    lt_feats,
                    panel,
                    neu_origins,
                    cov,
                    hol,
                    "lgbm_linear_tree_ifs",
                    delta_t=dt,
                ),
            ),
            (
                "hinge_plus_lgbm_ifs",
                predict_two_stage_lgbm(
                    hinge,
                    r2_models,
                    r2_feats,
                    panel,
                    neu_origins,
                    cov,
                    hol,
                    "hinge_plus_lgbm_ifs",
                    weather="era5",
                    delta_t=dt,
                ),
            ),
            (
                "hinge_plus_chronos2_ifs",
                run_hinge_plus_chronos2(
                    hinge,
                    panel,
                    neu_origins,
                    config,
                    "hinge_plus_chronos2_ifs",
                    pipe,
                    weather="era5",
                    delta_t=dt,
                ),
            ),
        ):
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
    cf_df.to_parquet(OUT_DIR / "ladder_counterfactuals.parquet", index=False)

    # Rung 3: Apply strictly causal online temperature-stratified CQR to Rung 1, Rung 2b, Rung 4, + raw LightGBM & Chronos-2
    _log("=== Rung 3: Applying strictly causal temperature-stratified online CQR ===")
    for base_name in ("ridge_hinge_ifs", "hinge_plus_lgbm_ifs", "hinge_plus_chronos2_ifs"):
        poc_fc[f"{base_name}_cqr"] = apply_causal_regime_cqr(
            poc_fc[base_name], panel, wd, f"{base_name}_cqr"
        )
    for cached_name in (
        "lightgbm_ifs",
        "chronos2_ifs",
        "timestral_ifs",
        "t0gamma_ifs",
        "timesfm3_ifs",
    ):
        df_c = pd.read_parquet(POC_DIR / f"forecasts_{cached_name}.parquet")
        df_c = df_c[df_c["site_code"].isin(panel.sites)].copy()
        poc_fc[cached_name] = df_c
        if cached_name in ("lightgbm_ifs", "chronos2_ifs"):
            poc_fc[f"{cached_name}_cqr"] = apply_causal_regime_cqr(
                df_c, panel, wd, f"{cached_name}_cqr"
            )

    # Simple 50/50 equal-weight probabilistic linear pool: pure non-TSFM (hinge_plus_lgbm_cqr) + best TSFM (hinge_plus_chronos2_cqr)
    q_cols = [f"q{int(q * 100):02d}" for q in QUANTILES]
    ens = poc_fc["hinge_plus_lgbm_ifs_cqr"][
        ["site_code", "origin", "target", "lead_hours", *q_cols]
    ].merge(
        poc_fc["hinge_plus_chronos2_ifs_cqr"][["site_code", "origin", "target", *q_cols]],
        on=["site_code", "origin", "target"],
        suffixes=("_a", "_b"),
    )
    ens_df = ens[["site_code", "origin", "target", "lead_hours"]].copy()
    ens_df["model"] = "ensemble_hinge_lgbm_c2_cqr"
    for qc in q_cols:
        ens_df[qc] = (0.5 * ens[f"{qc}_a"] + 0.5 * ens[f"{qc}_b"]).astype("float32")
    ens_df["point"] = ens_df["q50"]
    poc_fc["ensemble_hinge_lgbm_c2_cqr"] = ens_df

    # ------------------------------------------------------------------ #
    # 3. Score Full 69-Origin PoC Ladder across All Regimes
    # ------------------------------------------------------------------ #
    _log("=== Scoring Full 69-Origin PoC Ladder ===")
    poc_rows = []
    for m_name, df_m in poc_fc.items():
        f = df_m.merge(y_long, on=["target", "site_code"], how="inner")
        f = f.merge(ts_df, on="target", how="left")
        f = f.merge(
            wd[["site_code", "local_date", "t_mean", "t_max", "is_hw", "is_cs"]],
            on=["site_code", "local_date"],
            how="left",
        )
        regimes = {
            "all_days": np.ones(len(f), dtype=bool),
            "neutral_14_16": (f["t_mean"] >= 14.0) & (f["t_mean"] < 16.0),
            "tmean_le_2": f["t_mean"] <= 2.0,
            "ukhsa_coldspell": f["is_cs"].fillna(False),
            "tmax_ge_28": f["t_max"] >= 28.0,
            "met_heatwave": f["is_hw"].fillna(False),
        }
        for rname, rmask in regimes.items():
            poc_rows.append(
                {"model": m_name, "regime": rname, **_score_block(f.loc[rmask], site_means)}
            )
    poc_scores = pd.DataFrame(poc_rows)
    poc_scores.to_csv(OUT_DIR / "ladder_poc_scores.csv", index=False)

    # ------------------------------------------------------------------ #
    # 4. Score 18 Core Extreme-Event Days (Accuracy + Real Uplift Capture)
    # ------------------------------------------------------------------ #
    _log("=== Scoring 18 Core 2025/26 Extreme-Event Days ===")
    # Also load existing Chronos-2, T0-gamma, Timestral, LightGBM IFS on the exact same 18 days
    ev_all_models: dict[str, pd.DataFrame] = {
        k: v for k, v in ev_fc.items() if not k.endswith("_neutral15")
    }
    for cm in ("chronos2", "timestral", "t0gamma", "lightgbm"):
        raw_c = pd.read_parquet(P1_DIR / "cache" / f"{cm}_1c.parquet")
        for sub_m in raw_c["model"].unique():
            if sub_m == "lightgbm_ifs_heat":
                continue
            ev_all_models[f"{sub_m}_base"] = raw_c[
                (raw_c["model"] == sub_m) & (raw_c["variant"] == "ifs")
            ].copy()

    ev_rows = []
    for m_name, df_m in ev_all_models.items():
        f = df_m.merge(y_long, on=["target", "site_code"], how="inner")
        if "local_date" not in f.columns:
            f = f.merge(ts_df, on="target", how="left")
        f = f.merge(
            ev_days_df.rename(columns={"date": "local_date"})[["local_date", "event_type"]],
            on="local_date",
            how="inner",
        )
        for et in ("heatwave", "cold spell"):
            ev_rows.append(
                {
                    "model": m_name,
                    "event_type": et,
                    **_score_block(f[f["event_type"] == et], site_means),
                }
            )
    ev_scores = pd.DataFrame(ev_rows)
    ev_scores.to_csv(OUT_DIR / "ladder_extreme18_scores.csv", index=False)

    # Real event uplift capture for our new models (F(ifs) - F(neutral_15c))
    esd = pd.read_csv(PROJECT_ROOT / "code" / "reports" / "extreme_events" / "event_site_days.csv")
    esd["local_date"] = pd.to_datetime(esd["date"]).dt.normalize()
    esd["obs_uplift_pct"] = 100.0 * (esd["kw"] / np.maximum(esd["ref_kw"], 1e-6) - 1.0)
    up_rows = []
    for base_m in ("ridge_hinge_ifs", "hinge_plus_lgbm_ifs", "hinge_plus_chronos2_ifs"):
        d_real = (
            ev_fc[base_m]
            .merge(ts_df, on="target", how="left")
            .groupby(["site_code", "local_date"])["point"]
            .mean()
            .rename("p_real")
        )
        d_neu = (
            ev_fc[f"{base_m.replace('_ifs', '')}_neutral15"]
            .merge(ts_df, on="target", how="left")
            .groupby(["site_code", "local_date"])["point"]
            .mean()
            .rename("p_neu")
        )
        m_u = pd.concat([d_real, d_neu], axis=1).reset_index()
        m_u["pred_uplift_pct"] = 100.0 * (m_u["p_real"] / np.maximum(m_u["p_neu"], 0.1) - 1.0)
        m_u = m_u.merge(
            ev_days_df.rename(columns={"date": "local_date"})[["local_date", "event_type"]],
            on="local_date",
        )
        m_u = m_u.merge(
            esd[["site_code", "local_date", "obs_uplift_pct"]],
            on=["site_code", "local_date"],
            how="inner",
        )
        for et, g in m_u.groupby("event_type"):
            bs = g.groupby("site_code")[["pred_uplift_pct", "obs_uplift_pct"]].mean()
            up_rows.append(
                {
                    "model": base_m,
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
    up_df.to_csv(OUT_DIR / "ladder_real_uplift.csv", index=False)

    # ------------------------------------------------------------------ #
    # 5. Counterfactual Curve & Regime-Consistency Summary for Rungs 1, 2a, 2b, 4
    # ------------------------------------------------------------------ #
    cf_df["site_group"] = cf_df["site_code"].map(meta["site_group"])
    cf_df["response_class"] = cf_df["site_code"].map(meta["response_class"])
    cf_df["smean"] = cf_df["site_code"].map(meta["mean_kw"])
    cf_df["month"] = pd.to_datetime(cf_df["local_date"]).dt.month
    cf_df["season_ctx"] = np.where(cf_df["month"].isin([6, 7, 9]), "warm_context", "cool_context")
    cf_df["width80"] = cf_df["q90"] - cf_df["q10"]

    noc = cf_df[cf_df["site_group"] != "on-site CHP"]
    day = (
        noc.groupby(
            ["model", "season_ctx", "site_code", "response_class", "smean", "origin", "delta_t"]
        )
        .agg(daily_mean=("point", "mean"), w80=("width80", "mean"))
        .reset_index()
    )
    b0 = day[day["delta_t"] == 0.0][["model", "site_code", "origin", "daily_mean", "w80"]].rename(
        columns={"daily_mean": "base_m", "w80": "base_w"}
    )
    day = day.merge(b0, on=["model", "site_code", "origin"])
    day["pct_mean"] = (
        100.0 * (day["daily_mean"] - day["base_m"]) / np.maximum(day["base_m"], 0.1 * day["smean"])
    )
    day["pct_w80"] = (
        100.0 * (day["w80"] - day["base_w"]) / np.maximum(day["base_w"], 0.02 * day["smean"])
    )

    cf_curve = (
        day.groupby(["model", "site_code", "delta_t"])[["pct_mean", "pct_w80"]]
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
    cf_curve.to_csv(OUT_DIR / "ladder_cf_curves.csv", index=False)
    cf_ctx.to_csv(OUT_DIR / "ladder_cf_by_season.csv", index=False)

    # Print crisp headline summary tables
    _log("=== HEADLINE 69-ORIGIN PoC LADDER (all_days, tmean_le_2, tmax_ge_28, met_heatwave) ===")
    for reg in ("all_days", "tmean_le_2", "tmax_ge_28", "met_heatwave"):
        sub = poc_scores[poc_scores["regime"] == reg].sort_values("ncrps_pct")
        _log(f"\n--- {reg} (sorted by nCRPS) ---")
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

    _log("\n=== 18 CORE EXTREME DAYS (12 Heatwave Days + 6 Cold-Spell Days) ===")
    for et in ("heatwave", "cold spell"):
        sub = ev_scores[ev_scores["event_type"] == et].sort_values("ncrps_pct")
        _log(f"\n--- 18-day {et} (sorted by nCRPS) ---")
        _log(
            sub[
                ["model", "nmae_pct", "ncrps_pct", "bias_pct", "peak16_20_bias_pct", "cov80_pct"]
            ].to_string(index=False)
        )

    _log("\n=== REAL EXTREME-EVENT UPLIFT CAPTURE (New Ladder) ===")
    _log(up_df.to_string(index=False))

    _log("\n=== COUNTERFACTUAL CURVES (No-CHP, dT = -18, -14, +12, +16) ===")
    print(
        cf_curve[cf_curve["delta_t"].isin([-18.0, -14.0, 12.0, 16.0])]
        .pivot(index="model", columns="delta_t", values="pct_mean")
        .round(2)
        .to_string()
    )
    _log("\n=== WARM vs COOL CONTEXT AT dT = -14 & +16 (Proving Zero Regime Flip!) ===")
    print(
        cf_ctx[cf_ctx["delta_t"].isin([-14.0, 16.0])]
        .pivot(index=["model", "season_ctx"], columns="delta_t", values="pct_mean")
        .round(2)
        .to_string()
    )

    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 1),
                "poc_scores": poc_scores.to_dict(orient="records"),
                "extreme18_scores": ev_scores.to_dict(orient="records"),
                "real_uplift": up_df.to_dict(orient="records"),
            },
            indent=2,
            default=str,
        )
    )
    _log(f"Forecast ladder complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
