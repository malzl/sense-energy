"""Site profile and pooled LightGBM forecasts for the unseen-trust study."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import LOCAL_TZ
from .features import _holiday_set


@dataclass
class SiteBlocks:
    dates: pd.DatetimeIndex
    index: pd.DatetimeIndex
    sites: pd.Index
    x: np.ndarray  # target period x site x feature
    y: np.ndarray  # target kW / observed context mean
    scale: np.ndarray
    profile: np.ndarray


def site_blocks(kw, origins, eligible, weeks, forecast_weather=None, causal_prior=None):
    """Local-clock shape, nested multi-window summaries (normalised by recent 2w scale to avoid
    seasonal/plant drift), optional known-ahead IFS weather & causal thermal prior, and lags."""
    arr = kw.to_numpy()
    local = kw.index.tz_convert(LOCAL_TZ)
    slot = (local.hour * 2 + local.minute // 30).to_numpy()
    dow = local.dayofweek.to_numpy()
    holidays = _holiday_set(range(local.year.min(), local.year.max() + 1))
    nsites = len(kw.columns)
    xs, ys, scales, profiles, dates, targets = [], [], [], [], [], []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="All-NaN|Mean of empty")
        for o in origins:
            start, end = o.history_start[weeks], o.history_stop
            start_2w = max(start, o.history_start[2])
            hist = arr[start:end]
            hist_2w = arr[start_2w:end]
            local_slot, local_dow = slot[start:end], dow[start:end]
            slot_2w, dow_2w = slot[start_2w:end], dow[start_2w:end]
            target = o.target_pos
            d = o.target_day
            if len(target) != 48 or not np.array_equal(slot[target], np.arange(48)):
                raise ValueError("The study schedule requires a standard local target day")
            valid = eligible.loc[d, kw.columns].to_numpy()

            # Normalise by recent 2-week local scale (inside [start, end)) so longer 6w/12w
            # budgets add multi-week context without corrupting scale under seasonal/CHP drift.
            scale_2w = np.nanmean(hist_2w, axis=0)
            scale_w = np.nanmean(hist, axis=0)
            scale = np.where(np.isfinite(scale_2w) & (scale_2w > 0), scale_2w, scale_w)
            scale[~valid | ~np.isfinite(scale) | (scale <= 0)] = np.nan

            overall = np.nanmedian(hist, axis=0)
            overall_2w = np.nanmedian(hist_2w, axis=0)
            overall_2w = np.where(np.isfinite(overall_2w), overall_2w, overall)

            hourly = np.stack([np.nanmedian(hist[local_slot == s], axis=0) for s in range(48)])
            hourly = np.where(np.isfinite(hourly), hourly, overall)
            hourly_2w = np.stack([np.nanmedian(hist_2w[slot_2w == s], axis=0) for s in range(48)])
            hourly_2w = np.where(np.isfinite(hourly_2w), hourly_2w, hourly)

            same_dow = local_dow == d.dayofweek
            profile = np.stack(
                [np.nanmedian(hist[same_dow & (local_slot == s)], axis=0) for s in range(48)]
            )
            profile = np.where(np.isfinite(profile), profile, hourly)
            same_dow_2w = dow_2w == d.dayofweek
            profile_2w = np.stack(
                [np.nanmedian(hist_2w[same_dow_2w & (slot_2w == s)], axis=0) for s in range(48)]
            )
            profile_2w = np.where(np.isfinite(profile_2w), profile_2w, profile)

            profile[:, ~valid] = np.nan
            # All target days are at least 7.5 hours after issue. Both elapsed
            # lags below are fully available, including on clock-change weekends.
            assert (target - 96 >= start).all() and (target - 96 < end).all()
            cols = [
                profile_2w / scale,
                profile / scale,
                hourly_2w / scale,
                hourly / scale,
                arr[target - 336] / scale,
                arr[target - 96] / scale,
                np.nanmean(hist[-48:], axis=0) / scale,
                np.nanmean(hist[-336:], axis=0) / scale,
                scale_w / scale,
                hist[-1] / scale,
                np.nanmedian(np.abs(hist_2w - overall_2w), axis=0) / scale,
                np.log1p(scale),
                np.arange(48)[:, None],
                d.dayofweek,
                d.month,
            ]
            if forecast_weather is not None:
                f_t2m = forecast_weather["ifs_t2m"][d]  # 48 x nsites
                f_wnd = forecast_weather["ifs_wind"][d]
                past_t2m = np.nanmean(forecast_weather["era_t2m"][start_2w:end], axis=0)
                past_t2m = np.where(np.isfinite(past_t2m), past_t2m, np.nanmean(f_t2m, axis=0))
                cols.extend(
                    [
                        f_t2m,
                        np.clip(14.0 - f_t2m, 0.0, None),
                        np.clip(f_t2m - 20.0, 0.0, None),
                        f_t2m - past_t2m[None, :],
                        f_wnd,
                    ]
                )
            if causal_prior is not None:
                # Donor-estimated empirical-Bayes causal thermal response multiplier
                cols.append(causal_prior[d])
            # Keep holiday indicator in final slot (-1) for invariant feature-index tests
            cols.append(float(np.datetime64(d.date(), "D") in holidays))
            xs.append(np.stack([np.broadcast_to(v, (48, nsites)) for v in cols], axis=-1))
            ys.append(arr[target] / scale)
            profiles.append(profile)
            scales.append(np.broadcast_to(scale, (48, nsites)))
            dates.extend([d] * 48)
            targets.extend(target)
    return SiteBlocks(
        pd.DatetimeIndex(dates),
        kw.index[targets],
        kw.columns,
        np.concatenate(xs).astype("float32"),
        np.concatenate(ys).astype("float32"),
        np.concatenate(scales),
        np.concatenate(profiles),
    )


TREE_OPTIONS = (40, 100, 200)


def fit_booster(block, rows, sites, threads):
    x = block.x[rows][:, sites]
    y = block.y[rows][:, sites]
    finite = np.isfinite(y)
    model = lgb.train(
        {
            "objective": "regression_l1",
            "num_leaves": 31,
            "learning_rate": 0.08,
            "min_data_in_leaf": 80,
            "max_bin": 63,
            "num_threads": threads,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            "seed": 17,
        },
        lgb.Dataset(x[finite], label=y[finite]),
        num_boost_round=max(TREE_OPTIONS),
    )
    return model, int(finite.sum())


def apply_booster(model, block, rows, sites, trees, threads):
    x = block.x[rows][:, sites]
    scale = block.scale[rows][:, sites]
    mask = np.isfinite(scale)
    out = np.full(scale.shape, np.nan)
    if mask.any():
        out[mask] = (
            np.maximum(0, model.predict(x[mask], num_iteration=trees, num_threads=threads))
            * scale[mask]
        )
    return out


def site_nmae(prediction, actual):
    observed = np.isfinite(actual) & np.isfinite(prediction)
    den = np.where(observed, actual, 0).sum(axis=0)
    error = np.where(observed, np.abs(actual - prediction), 0).sum(axis=0)
    return float(np.mean(error[den > 0] / den[den > 0]) * 100)


def interval_score(source_y, source_p, source_scale, test_y, test_p, test_scale):
    """Source-only empirical 80% absolute residual radius; evaluate by target site."""
    ratio = np.abs(source_y - source_p) / source_scale
    radius = float(np.nanquantile(ratio, 0.8))
    width = radius * test_scale
    lo = np.maximum(0, test_p - width)
    hi = np.maximum(0, test_p + width)
    mask = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(test_y)
    hits = ((test_y >= lo) & (test_y <= hi) & mask).sum(axis=0)
    lengths = np.where(mask, hi - lo, 0).sum(axis=0)
    totals = np.where(mask, test_y, 0).sum(axis=0)
    return radius, np.isfinite(ratio).sum(), mask.sum(axis=0), hits, lengths, totals


def cqr_interval_score(
    source_y, source_lo, source_hi, source_scale, test_y, test_lo, test_hi, test_scale
):
    """Width-normalized Conformalized Quantile Regression (Romano et al. 2019; Sesia & Candes
    2020) calibrated strictly on donor-trust [q10, q90] nonconformity scores scaled by the model's
    own conditional interval width (floored at 0.1 * local context mean) so both expansion and
    contraction preserve diurnal and cross-site heteroskedasticity."""
    s_lo = np.minimum(source_lo, source_hi)
    s_hi = np.maximum(source_lo, source_hi)
    t_lo = np.minimum(test_lo, test_hi)
    t_hi = np.maximum(test_lo, test_hi)
    s_width = np.maximum(s_hi - s_lo, 0.10 * source_scale)
    t_width = np.maximum(t_hi - t_lo, 0.10 * test_scale)
    valid_src = (
        np.isfinite(source_y)
        & np.isfinite(s_lo)
        & np.isfinite(s_hi)
        & np.isfinite(s_width)
        & (s_width > 0)
    )
    scores = np.where(
        valid_src,
        np.maximum(s_lo - source_y, source_y - s_hi) / s_width,
        np.nan,
    )
    finite_scores = scores[np.isfinite(scores)]
    n_src = len(finite_scores)
    # Finite-sample conformal quantile level ceil((n+1)*0.8)/n
    level = min(1.0, np.ceil((n_src + 1) * 0.8) / max(n_src, 1))
    delta = float(np.quantile(finite_scores, level)) if n_src else 0.0
    pad = delta * t_width
    lo = np.maximum(0.0, t_lo - pad)
    hi = np.maximum(lo, t_hi + pad)
    mask = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(test_y)
    hits = ((test_y >= lo) & (test_y <= hi) & mask).sum(axis=0)
    lengths = np.where(mask, hi - lo, 0).sum(axis=0)
    totals = np.where(mask, test_y, 0).sum(axis=0)
    return delta, n_src, mask.sum(axis=0), hits, lengths, totals, lo, hi


def conditional_interval_diagnostics(lo, hi, test_y, test_index) -> dict:
    """Conditional calibration across night (00-06), workday peak (09-17 Mon-Fri), sites, and
    2-bound quantile pinball loss (% of observed demand)."""
    local = pd.DatetimeIndex(test_index).tz_convert(LOCAL_TZ)
    hour = np.asarray(local.hour)
    weekday = np.asarray(local.dayofweek < 5)
    night = (hour >= 0) & (hour < 6)
    workday = weekday & (hour >= 9) & (hour < 17)
    mask = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(test_y)
    covered = (test_y >= lo) & (test_y <= hi)
    site_slots = mask.sum(axis=0)
    site_cov = np.divide(
        (covered & mask).sum(axis=0),
        site_slots,
        out=np.full(test_y.shape[1], np.nan),
        where=site_slots > 0,
    )
    # Two-bound pinball loss at alpha=0.10 (lo) and alpha=0.90 (hi)
    e_lo = test_y - lo
    e_hi = test_y - hi
    pb_lo = np.where(e_lo >= 0, 0.1 * e_lo, -0.9 * e_lo)
    pb_hi = np.where(e_hi >= 0, 0.9 * e_hi, -0.1 * e_hi)
    pb_sum = np.where(mask, pb_lo + pb_hi, 0.0).sum()
    dem_sum = np.where(mask, test_y, 0.0).sum()

    def _sub_cov(row_mask):
        m = mask[row_mask]
        c = covered[row_mask] & m
        s = m.sum(axis=0)
        sc = np.divide(c.sum(axis=0), s, out=np.full(test_y.shape[1], np.nan), where=s > 0)
        return float(100 * np.nanmean(sc))

    width_sum = np.where(mask, hi - lo, 0.0).sum(axis=0)
    dem_site = np.where(mask, test_y, 0.0).sum(axis=0)
    rel_w = np.divide(width_sum, dem_site, out=np.full(test_y.shape[1], np.nan), where=dem_site > 0)
    return {
        "equal_site_coverage_pct": round(float(100 * np.nanmean(site_cov)), 2),
        "night_00_06_coverage_pct": round(_sub_cov(night), 2),
        "workday_09_17_coverage_pct": round(_sub_cov(workday), 2),
        "between_site_coverage_sd_pct": round(float(100 * np.nanstd(site_cov)), 2),
        "equal_site_width_pct": round(float(100 * np.nanmean(rel_w)), 2),
        "two_bound_pinball_pct_of_demand": round(float(100 * pb_sum / dem_sum), 3)
        if dem_sum > 0
        else np.nan,
    }
