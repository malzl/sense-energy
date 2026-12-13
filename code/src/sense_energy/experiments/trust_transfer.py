"""Run the historical onboarding study for a trust excluded from model development."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.trust_transfer import (
    model_confidence_set,
    score_transfer,
    seasonal_completion_audit,
    summarise_transfer,
    weighted_peak_sensitivity,
)
from ..config import INTERIM_DIR, REPORTS_DIR
from .trust_transfer_cohort import write_selection_tables
from .trust_transfer_data import WINDOWS, case_eligibility, load_transfer_panel, transfer_origins
from .trust_transfer_pooled import (
    TREE_OPTIONS,
    apply_booster,
    conditional_interval_diagnostics,
    cqr_interval_score,
    fit_booster,
    interval_score,
    site_blocks,
    site_nmae,
)

OUTPUT = REPORTS_DIR / "trust_transfer"
PERIODS = {
    "fit": ("2023-04-01", "2024-06-30"),
    "select": ("2024-07-01", "2024-09-30"),
    "calibrate": ("2024-10-02", "2024-12-30"),
    "test": ("2025-01-01", "2026-05-08"),
}


def schedule(panel):
    return {
        name: [
            o for o in transfer_origins(panel.actual.index, start, end) if len(o.target_pos) == 48
        ]
        for name, (start, end) in PERIODS.items()
    }


def train_group(block, group, trusts, rows, threads):
    """Use the same fitted trees at two candidate iteration counts. All decisions use donors."""
    src = trusts != group
    dst = ~src
    fit, count = fit_booster(block, rows["fit"], src, threads)
    select = rows["select"]
    truth = (block.scale[select] * block.y[select])[:, src]
    scores = [
        site_nmae(apply_booster(fit, block, select, src, n, threads), truth) for n in TREE_OPTIONS
    ]
    trees = TREE_OPTIONS[int(np.argmin(scores))]
    cal, test = rows["calibrate"], rows["test"]
    cal_pred = apply_booster(fit, block, cal, src, trees, threads)
    test_pred = apply_booster(fit, block, test, dst, trees, threads)
    evaluation = interval_score(
        (block.scale[cal] * block.y[cal])[:, src],
        cal_pred,
        block.scale[cal][:, src],
        (block.scale[test] * block.y[test])[:, dst],
        test_pred,
        block.scale[test][:, dst],
    )
    audit = {
        "heldout_trust": group,
        "donor_trusts": len(np.unique(trusts[src])),
        "donor_sites": int(src.sum()),
        "test_sites": int(dst.sum()),
        "fit_half_hours": count,
        "trees": trees,
        **{f"source_validation_nmae_{n}": val for n, val in zip(TREE_OPTIONS, scores, strict=True)},
    }
    return group, trees, test_pred, evaluation, audit


def calibration_rows(method, sites, trust, evaluation):
    radius, n, sizes, hits, lengths, demand = evaluation
    return [
        dict(
            method=method,
            site=site,
            trust=trust,
            radius=radius,
            source_calibration_slots=n,
            slots=int(count),
            hits=int(hit),
            total_width_kw=width,
            demand_kw=load,
        )
        for site, count, hit, width, load in zip(sites, sizes, hits, lengths, demand, strict=True)
    ]


def _build_causal_prior(kw, origins, weather_bundle):
    """Map donor-era empirical-Bayes hourly thermal slopes (fit on pre-July-2024 data only)
    onto D-1 00 UTC IFS forecast temperature anomalies, closing the causal-to-forecast loop."""
    local = kw.index.tz_convert("Europe/London")
    fit_end = pd.Timestamp("2024-06-30", tz="Europe/London").tz_convert("UTC")
    mask_fit = kw.index <= fit_end
    y_fit = kw.loc[mask_fit].to_numpy(dtype="float64")
    t_fit = weather_bundle["era_t2m"][mask_fit].astype("float64")
    hrs = local[mask_fit].hour.to_numpy()
    # Estimate pooled within-site-hour log-demand sensitivity to cold (<14C) and heat (>20C) on fit period
    beta_cold = np.zeros(24, dtype="float32")
    beta_heat = np.zeros(24, dtype="float32")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_y = np.where(y_fit > 0, np.log(y_fit), np.nan)
    hdd = np.clip(14.0 - t_fit, 0.0, None)
    cdd = np.clip(t_fit - 20.0, 0.0, None)
    for h in range(24):
        mh = hrs == h
        yh = log_y[mh] - np.nanmean(log_y[mh], axis=0, keepdims=True)
        ch = hdd[mh] - np.nanmean(hdd[mh], axis=0, keepdims=True)
        hh = cdd[mh] - np.nanmean(cdd[mh], axis=0, keepdims=True)
        ok = np.isfinite(yh) & np.isfinite(ch) & np.isfinite(hh)
        if ok.sum() > 200:
            X = np.column_stack([ch[ok], hh[ok]])
            b, *_ = np.linalg.lstsq(X, yh[ok], rcond=None)
            beta_cold[h], beta_heat[h] = float(b[0]), float(b[1])

    prior = {}
    slot_hr = np.arange(48) // 2
    bc_slot = beta_cold[slot_hr][:, None]
    bh_slot = beta_heat[slot_hr][:, None]
    for o in origins:
        d = o.target_day
        start_2w = o.history_start[2]
        stop = o.history_stop
        past_t = weather_bundle["era_t2m"][start_2w:stop]
        fut_t = weather_bundle["ifs_t2m"][d]  # 48 x S
        past_hdd = np.nanmean(np.clip(14.0 - past_t, 0.0, None), axis=0)
        past_cdd = np.nanmean(np.clip(past_t - 20.0, 0.0, None), axis=0)
        past_hdd = np.where(np.isfinite(past_hdd), past_hdd, 0.0)
        past_cdd = np.where(np.isfinite(past_cdd), past_cdd, 0.0)
        dhdd = np.clip(14.0 - fut_t, 0.0, None) - past_hdd[None, :]
        dcdd = np.clip(fut_t - 20.0, 0.0, None) - past_cdd[None, :]
        prior[d] = np.exp(np.clip(bc_slot * dhdd + bh_slot * dcdd, -0.35, 0.35)).astype("float32")
    return prior


def run_pooled(panel, schedules, output, workers, threads, weather_bundle=None):
    from .trust_transfer_models import load_transfer_weather

    kw = panel.actual * 2
    origins = [o for split in schedules.values() for o in split]
    if weather_bundle is None:
        weather_bundle = load_transfer_weather(kw, origins)
    causal_prior = _build_causal_prior(kw, origins, weather_bundle)
    trusts = panel.cohort.loc[kw.columns, "trust_id"].to_numpy()
    groups = np.unique(trusts)
    for weeks in WINDOWS:
        print(f"Building features for {weeks} weeks", flush=True)
        eligible = case_eligibility(panel, origins, (weeks,))
        block = site_blocks(
            kw, origins, eligible, weeks, forecast_weather=weather_bundle, causal_prior=causal_prior
        )
        rows = {
            stage: block.dates.isin([o.target_day for o in days])
            for stage, days in schedules.items()
        }
        test = rows["test"]
        caltest = test | rows["calibrate"]
        pooled = np.full(block.scale[test].shape, np.nan)
        familiar = pooled.copy()
        # The familiar-trust reference adds the recipient's old data to training only.
        # Its iteration count is still the selection made by that recipient's donor fold.
        known_fit, _ = fit_booster(block, rows["fit"], np.ones(len(trusts), bool), threads)
        audits, intervals = [], []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(train_group, block, g, trusts, rows, threads) for g in groups
            ]
            for i, f in enumerate(futures):
                group, trees, pred, evaluation, audit = f.result()
                dst = trusts == group
                pooled[:, dst] = pred
                familiar[:, dst] = apply_booster(known_fit, block, test, dst, trees, threads)
                intervals.extend(
                    calibration_rows(f"pooled_gbm_{weeks}w", block.sites[dst], group, evaluation)
                )
                audits.append(audit)
                if (i + 1) % 5 == 0:
                    print(
                        f"{weeks} weeks: completed {i + 1}/{len(groups)} held-out trusts",
                        flush=True,
                    )
        columns = kw.columns
        pd.DataFrame(pooled, index=block.index[test], columns=columns).to_parquet(
            output / f"pooled_gbm_{weeks}w.parquet"
        )
        pd.DataFrame(familiar, index=block.index[test], columns=columns).to_parquet(
            output / f"familiar_{weeks}w.parquet"
        )
        for name, values in [("profile", block.profile), ("scale", block.scale)]:
            pd.DataFrame(values[caltest], index=block.index[caltest], columns=columns).to_parquet(
                output / f"{name}_{weeks}w.parquet"
            )
        pd.DataFrame(intervals).to_csv(output / f"gbm_calibration_{weeks}w.csv", index=False)
        pd.DataFrame(audits).to_csv(output / f"folds_{weeks}w.csv", index=False)


def transfer_subgroups(cohorts, site_scores, trust_scores, multi):
    strata = {
        "original": cohorts.in_poc,
        "additional": ~cohorts.in_poc,
        "CHP": cohorts.chp.eq(True).fillna(False),
        "no_CHP": cohorts.chp.eq(False).fillna(False),
        "CHP_unknown": cohorts.chp.isna(),
    }
    use = cohorts.site_use.str.lower()
    use_groups = np.select(
        [
            use.str.contains("acute").to_numpy(dtype=bool),
            use.str.contains("mental health").to_numpy(dtype=bool),
            use.str.startswith("community hospital").to_numpy(dtype=bool),
        ],
        ["acute hospital", "mental health", "community hospital or clinic"],
        default="other or unknown",
    )
    supply_groups = cohorts.coverage_flag.where(
        cohorts.coverage_flag.isin(["ok", "meter_gaps"]), "other or missing"
    )
    for prefix, groups in [("site use", use_groups), ("supply validation", supply_groups)]:
        for group in np.unique(groups):
            strata[f"{prefix} / {group}"] = groups == group
    subgroups = []
    for label, mask in strata.items():
        chosen = site_scores
        chosen = chosen[chosen.site.isin(cohorts.index[mask])]
        aggregate, _ = summarise_transfer(chosen, trust_scores.iloc[0:0], multi)
        subgroups.append(aggregate[aggregate.scope == "all"].assign(subgroup=label))
    subgroups = pd.concat(subgroups, ignore_index=True)
    return subgroups


def _eric_regional_reweight(site_scores: pd.DataFrame, cohort: pd.DataFrame) -> list[dict]:
    """Reweight site nMAE by 2023/24 English NHS ERIC regional site shares to audit sensitivity
    to the 39.7% East of England sample concentration."""
    eric_path = INTERIM_DIR / "eric_2023_24_site.parquet"
    if not eric_path.exists():
        return []
    eric = pd.read_parquet(eric_path, columns=["site_code", "commissioning_region"])
    pop_shares = (
        eric.drop_duplicates("site_code")["commissioning_region"]
        .dropna()
        .value_counts(normalize=True)
    )
    reg_map = cohort["commissioning_region"].to_dict()
    rows = []
    for m, g in site_scores.groupby("method"):
        g = g.dropna(subset=["site_nmae_pct"]).copy()
        g["region"] = g["site"].map(reg_map)
        reg_means = g.groupby("region")["site_nmae_pct"].mean()
        common_reg = reg_means.index.intersection(pop_shares.index)
        if len(common_reg):
            w = pop_shares.loc[common_reg]
            eric_est = float((reg_means.loc[common_reg] * w).sum() / w.sum())
        else:
            eric_est = np.nan
        rows.append(
            dict(
                method=m,
                sample_equal_site_nmae_pct=round(float(g["site_nmae_pct"].mean()), 2),
                equal_region_nmae_pct=round(float(reg_means.mean()), 2),
                eric_population_reweighted_nmae_pct=round(eric_est, 2),
            )
        )
    return rows


def run_score(panel, schedules, output):
    from .trust_transfer_models import (
        COV_QCOLS,
        COV_QUANTILES,
        QCOLS,
        QUANTILES,
        copula_trust_peaks,
        donor_selected_dispatch,
    )

    kw = panel.actual * 2
    cols = kw.columns
    trust = panel.cohort.loc[cols, "trust_id"]
    test_index = kw.index[np.concatenate([o.target_pos for o in schedules["test"]])]
    day0 = schedules["test"][0]
    hardware = 0.2 * kw.iloc[day0.history_start[2] : day0.history_stop].mean()
    site_fc, dispatch_fc, calibration, cqr_calibration, cond_diag, familiar, native = (
        {},
        {},
        [],
        [],
        {},
        [],
        [],
    )
    donor_quantiles_selected = {}
    test_actual = kw.loc[test_index]
    peaks = pd.read_parquet(output / "direct_peaks.parquet")
    base_peak_methods = {f"direct_peak_{w}w" for w in WINDOWS}
    if not base_peak_methods.issubset(set(peaks.method)):
        raise ValueError("Direct peak file must contain each requested history budget")
    peaks = peaks[peaks.method.isin(base_peak_methods)].copy()
    copula_frames = []
    for w in WINDOWS:
        scale = pd.read_parquet(output / f"scale_{w}w.parquet")
        raw = kw.reindex(scale.index)
        test = scale.index.isin(test_index)
        cal = ~test
        pooled = pd.read_parquet(output / f"pooled_gbm_{w}w.parquet")
        site_fc[f"pooled_gbm_{w}w"] = pooled
        calibration += pd.read_csv(output / f"gbm_calibration_{w}w.csv").to_dict("records")
        fc_known = pd.read_parquet(output / f"familiar_{w}w.parquet")
        assert fc_known.index.equals(test_index) and pooled.index.equals(test_index)
        for g in trust.unique():
            dst = trust == g
            truth = kw.loc[test_index, dst].to_numpy()
            for j, site in enumerate(cols[dst]):
                y, known, held = truth[:, j], fc_known[site].to_numpy(), pooled[site].to_numpy()
                valid = np.isfinite(y) & np.isfinite(known) & np.isfinite(held)
                if valid.any():
                    den = y[valid].sum()
                    familiar.append(
                        dict(
                            trust=g,
                            site=site,
                            weeks=w,
                            familiar_nmae=100 * np.abs(known[valid] - y[valid]).sum() / den,
                            transfer_nmae=100 * np.abs(held[valid] - y[valid]).sum() / den,
                        )
                    )
        c2_wide = pd.read_parquet(output / f"chronos2_{w}w.parquet")
        c2_ifs_path = output / f"chronos2_ifs_{w}w.parquet"
        c2_ifs_wide = pd.read_parquet(c2_ifs_path) if c2_ifs_path.exists() else None
        model_entries = [
            ("profile", pd.read_parquet(output / f"profile_{w}w.parquet"), None),
            ("chronos", c2_wide["q50"], c2_wide),
        ]
        if c2_ifs_wide is not None:
            model_entries.append(("chronos_ifs", c2_ifs_wide["q50"], c2_ifs_wide))

        for name, fc, q_wide in model_entries:
            if not fc.index.equals(scale.index) or not fc.columns.equals(cols):
                raise ValueError(f"{name} forecast keys disagree with evaluation origins or sites")
            method = f"{name}_{w}w"
            site_fc[method] = fc.loc[test_index]
            sym_lo_all = np.full(raw.loc[test].shape, np.nan)
            sym_hi_all = np.full(raw.loc[test].shape, np.nan)
            cqr_lo_all = np.full(raw.loc[test].shape, np.nan)
            cqr_hi_all = np.full(raw.loc[test].shape, np.nan)
            for g in trust.unique():
                dst = trust == g
                dst_mask = dst.to_numpy()
                evaluation = interval_score(
                    raw.loc[cal, ~dst].to_numpy(),
                    fc.loc[cal, ~dst].to_numpy(),
                    scale.loc[cal, ~dst].to_numpy(),
                    raw.loc[test, dst].to_numpy(),
                    fc.loc[test, dst].to_numpy(),
                    scale.loc[test, dst].to_numpy(),
                )
                calibration.extend(calibration_rows(method, cols[dst], g, evaluation))
                rad = evaluation[0]
                w_arr = rad * scale.loc[test, dst].to_numpy()
                p_arr = fc.loc[test, dst].to_numpy()
                sym_lo_all[:, dst_mask] = np.maximum(0.0, p_arr - w_arr)
                sym_hi_all[:, dst_mask] = np.maximum(0.0, p_arr + w_arr)
                if q_wide is not None:
                    cqr_ev = cqr_interval_score(
                        raw.loc[cal, ~dst].to_numpy(),
                        q_wide["q10"].loc[cal, ~dst].to_numpy(),
                        q_wide["q90"].loc[cal, ~dst].to_numpy(),
                        scale.loc[cal, ~dst].to_numpy(),
                        raw.loc[test, dst].to_numpy(),
                        q_wide["q10"].loc[test, dst].to_numpy(),
                        q_wide["q90"].loc[test, dst].to_numpy(),
                        scale.loc[test, dst].to_numpy(),
                    )
                    cqr_calibration.extend(
                        calibration_rows(f"{method}_cqr", cols[dst], g, cqr_ev[:6])
                    )
                    cqr_lo_all[:, dst_mask] = cqr_ev[6]
                    cqr_hi_all[:, dst_mask] = cqr_ev[7]
            if w == 6 and q_wide is not None:
                cond_diag[f"{method}_sym_donor"] = conditional_interval_diagnostics(
                    sym_lo_all, sym_hi_all, raw.loc[test].to_numpy(), raw.loc[test].index
                )
                cond_diag[f"{method}_cqr_donor"] = conditional_interval_diagnostics(
                    cqr_lo_all, cqr_hi_all, raw.loc[test].to_numpy(), raw.loc[test].index
                )
                cond_diag[f"{method}_native_q10_q90"] = conditional_interval_diagnostics(
                    np.maximum(0.0, q_wide["q10"].loc[test].to_numpy()),
                    np.maximum(0.0, q_wide["q90"].loc[test].to_numpy()),
                    raw.loc[test].to_numpy(),
                    raw.loc[test].index,
                )

        native_eligible = case_eligibility(panel, schedules["test"], (w,))
        if c2_ifs_wide is not None:
            disp_df, chosen_q = donor_selected_dispatch(
                kw,
                c2_ifs_wide,
                trust,
                hardware,
                schedules["calibrate"],
                schedules["test"],
            )
            dispatch_fc[f"chronos_ifs_{w}w"] = disp_df
            donor_quantiles_selected[f"{w}w"] = chosen_q
            copula_frames.append(
                copula_trust_peaks(
                    kw,
                    c2_ifs_wide.loc[test_index],
                    trust,
                    schedules["test"],
                    native_eligible,
                    w,
                    q_cols=COV_QCOLS,
                    q_levels=COV_QUANTILES,
                    method_name=f"chronos_ifs_copula_{w}w",
                )
            )
        copula_frames.append(
            copula_trust_peaks(
                kw,
                c2_wide.loc[test_index],
                trust,
                schedules["test"],
                native_eligible,
                w,
                q_cols=QCOLS,
                q_levels=QUANTILES,
                method_name=f"chronos_copula_{w}w",
            )
        )
        expected_peaks = native_eligible.T.groupby(trust).all().T
        direct = peaks.loc[peaks.method == f"direct_peak_{w}w"]
        for field in ("peak_kw", "peak_slot"):
            supplied = direct.pivot(index="day", columns="trust", values=field).reindex_like(
                expected_peaks
            )
            if not np.array_equal(np.isfinite(supplied.to_numpy()), expected_peaks.to_numpy()):
                raise ValueError(
                    f"Direct {w}-week peak availability differs from enrolled membership"
                )
        allowed = np.repeat(native_eligible.to_numpy(), 48, axis=0)
        models_to_check = ["profile", "pooled_gbm", "chronos"] + (
            ["chronos_ifs"] if c2_ifs_wide is not None else []
        )
        for model in models_to_check:
            method = f"{model}_{w}w"
            pred = site_fc[method]
            if not pred.index.equals(test_index) or not pred.columns.equals(cols):
                raise ValueError(f"{method} evaluation keys differ from the test panel")
            if not np.array_equal(np.isfinite(pred.to_numpy()), allowed):
                raise ValueError(
                    f"{method} forecast availability differs from its own history budget"
                )
            valid = pred.notna() & test_actual.notna()
            native.append(
                dict(
                    method=method,
                    weeks=w,
                    sites=int(valid.any().sum()),
                    available_site_days=int(native_eligible.to_numpy().sum()),
                    available_trust_days=int(expected_peaks.to_numpy().sum()),
                    observed_slots=int(valid.to_numpy().sum()),
                    complete_site_days=int(
                        valid.to_numpy().reshape(-1, 48, len(cols)).all(axis=1).sum()
                    ),
                    site_nmae_pct=site_nmae(pred.to_numpy(), test_actual.to_numpy()),
                )
            )
    all_peaks = pd.concat([peaks, *copula_frames], ignore_index=True) if copula_frames else peaks
    pd.DataFrame(calibration + cqr_calibration).to_csv(
        output / "calibration_sites.csv", index=False
    )
    pd.DataFrame(familiar).to_csv(output / "familiar_control.csv", index=False)
    result = score_transfer(
        kw.loc[test_index],
        site_fc,
        trust,
        {},
        hardware,
        split="test",
        direct_peaks=all_peaks,
        dispatch_forecasts_kw=dispatch_fc,
    )
    # Also compute q50-only battery score for chronos_ifs_6w so covariate vs quantile dispatch gain is decomposed
    q50_ablation = {}
    if "chronos_ifs_6w" in site_fc:
        res_q50 = score_transfer(
            kw.loc[test_index],
            {"chronos_6w": site_fc["chronos_6w"], "chronos_ifs_q50_6w": site_fc["chronos_ifs_6w"]},
            trust,
            {},
            hardware,
            split="test",
        )
        for r in res_q50["summary"].query("scope=='all'").to_dict("records"):
            q50_ablation[f"{r['method']}_{r['metric']}"] = round(float(r["estimate"]), 3)

    for name, frame in result.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    peak_sens = weighted_peak_sensitivity(result["trust_scores"], result["trust_days"])
    peak_sens.to_csv(output / "peak_weighting_sensitivity.csv", index=False)
    seasonal_cov = seasonal_completion_audit(result["coverage"])
    seasonal_cov.to_csv(output / "seasonal_completion.csv", index=False)

    six_w_methods = [m for m in site_fc if m.endswith("_6w")]
    mcs_nmae = model_confidence_set(result["site_scores"], six_w_methods, "site_nmae_pct")
    mcs_batt = model_confidence_set(result["site_scores"], six_w_methods, "battery_captured_pct")
    mcs_df = pd.concat([mcs_nmae, mcs_batt], ignore_index=True)
    mcs_df.to_csv(output / "model_confidence_set.csv", index=False)

    cohorts = panel.cohort.loc[cols]
    eric_rew = _eric_regional_reweight(result["site_scores"], cohorts)

    # Pre-release (< 2025-10-20) vs post-release (>= 2025-10-20) and UK bank-holiday 6w site nMAE
    from .features import _holiday_set

    local_t = test_index.tz_convert("Europe/London")
    ldates = local_t.tz_localize(None).normalize()
    hols = _holiday_set([2025, 2026])
    is_hol = np.asarray(ldates.isin(list(hols)), dtype=bool)
    is_post = np.asarray(ldates >= pd.Timestamp("2025-10-20"), dtype=bool)
    y_np = kw.loc[test_index, cols].to_numpy(dtype=float)
    common_mask_6w = np.isfinite(y_np)
    for m in six_w_methods:
        common_mask_6w &= np.isfinite(site_fc[m].to_numpy(dtype=float))

    def _masked_site_nmae(pred_arr: np.ndarray, row_mask: np.ndarray) -> float:
        m_all = common_mask_6w & row_mask[:, None]
        ae = np.where(m_all, np.abs(pred_arr - y_np), 0.0).sum(axis=0)
        den = np.where(m_all, y_np, 0.0).sum(axis=0)
        ok_s = den > 0
        return (
            round(float(100.0 * np.mean(ae[ok_s] / den[ok_s])), 3) if ok_s.any() else float("nan")
        )

    release_hol_split = {}
    for m in six_w_methods:
        arr = site_fc[m].to_numpy(dtype=float)
        release_hol_split[m] = {
            "all_99d_nmae_pct": _masked_site_nmae(arr, np.ones(len(test_index), dtype=bool)),
            "pre_release_59d_nmae_pct": _masked_site_nmae(arr, ~is_post),
            "post_release_40d_nmae_pct": _masked_site_nmae(arr, is_post),
            "bank_holidays_nmae_pct": _masked_site_nmae(arr, is_hol),
        }

    # Probabilistic 80% coverage of Schaake-copula trust-peak intervals (if present)
    copula_pi_cov = {}
    if copula_frames and "peak_q10" in all_peaks.columns:
        td_obs = result["trust_days"][
            ["trust", "day", "actual_peak_kw", "members"]
        ].drop_duplicates(["trust", "day"])
        td_obs = td_obs.assign(day=pd.to_datetime(td_obs["day"]))
        for cf_df in copula_frames:
            if cf_df.empty:
                continue
            m_name = str(cf_df["method"].iloc[0])
            merged = td_obs.merge(
                cf_df.assign(day=pd.to_datetime(cf_df["day"])), on=["trust", "day"], how="inner"
            )
            if not merged.empty:
                in80 = (merged["actual_peak_kw"] >= merged["peak_q10"]) & (
                    merged["actual_peak_kw"] <= merged["peak_q90"]
                )
                ms = merged["members"] > 1
                copula_pi_cov[m_name] = {
                    "all_trust_days": int(len(merged)),
                    "all_cov80_pct": round(float(100.0 * in80.mean()), 2),
                    "multisite_cov80_pct": round(float(100.0 * in80[ms].mean()), 2)
                    if ms.any()
                    else float("nan"),
                    "width80_pct_peak": round(
                        float(
                            100.0
                            * (merged["peak_q90"] - merged["peak_q10"]).sum()
                            / merged["actual_peak_kw"].sum()
                        ),
                        2,
                    ),
                }

    multi = set(trust.value_counts().loc[lambda n: n > 1].index)
    original_trusts = set(panel.cohort.loc[panel.cohort.in_poc, "trust_id"])
    new_site_scores = result["site_scores"].loc[lambda df: ~df.trust.isin(original_trusts)]
    new_peak_scores = result["trust_scores"].loc[lambda df: ~df.trust.isin(original_trusts)]
    new_trusts, _ = summarise_transfer(new_site_scores, new_peak_scores, multi)
    subgroups = transfer_subgroups(cohorts, result["site_scores"], result["trust_scores"], multi)
    subgroups.to_csv(output / "subgroups.csv", index=False)
    selection = write_selection_tables(panel, schedules["test"], output)
    write_summary(
        output,
        periods=schedules,
        selection=selection,
        result=result,
        subgroups=subgroups,
        calibration=pd.DataFrame(calibration + cqr_calibration),
        familiar=pd.DataFrame(familiar),
        native=pd.DataFrame(native),
        new_trusts=new_trusts,
        extra={
            "conditional_interval_diagnostics_6w": cond_diag,
            "donor_selected_dispatch_quantiles": donor_quantiles_selected,
            "covariate_vs_quantile_dispatch_6w": q50_ablation,
            "release_date_and_holiday_split_6w": release_hol_split,
            "copula_peak_interval_coverage": copula_pi_cov,
            "peak_weighting_sensitivity": json.loads(peak_sens.round(3).to_json(orient="records")),
            "seasonal_multisite_completion": json.loads(
                seasonal_cov.round(2).to_json(orient="records")
            ),
            "eric_regional_reweighting": eric_rew,
            "model_confidence_set_6w": json.loads(mcs_df.to_json(orient="records")),
        },
    )


def write_summary(
    output,
    periods,
    selection,
    result,
    subgroups,
    calibration,
    familiar,
    native,
    new_trusts,
    extra=None,
):
    """Small aggregate-only record; detailed per-site outcomes remain local CSVs."""

    def records(frame):
        return json.loads(frame.round(4).to_json(orient="records"))

    calibration = calibration.loc[calibration.slots > 0].copy()
    calibration["coverage_pct"] = 100 * calibration.hits / calibration.slots
    calibration["width_pct"] = 100 * calibration.total_width_kw / calibration.demand_kw
    uncertainty = calibration.groupby("method")[["coverage_pct", "width_pct"]].mean().reset_index()
    controls = []
    for weeks, fg in familiar.groupby("weeks"):
        fg = fg.assign(delta=fg.transfer_nmae - fg.familiar_nmae)
        by_trust = fg.groupby("trust").delta.agg(["sum", "count"]).to_numpy()
        rng = np.random.default_rng(20261124)
        draws = rng.integers(0, len(by_trust), size=(2000, len(by_trust)))
        sims = by_trust[draws].sum(axis=1)
        lo, hi = np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975])
        controls.append(
            dict(
                weeks=weeks,
                familiar_nmae=fg.familiar_nmae.mean(),
                transfer_nmae=fg.transfer_nmae.mean(),
                difference=fg.delta.mean(),
                lo=lo,
                hi=hi,
                sites=len(fg),
                trusts=len(by_trust),
            )
        )
    summary = {
        "design": {
            "test": "leave one trust out, repeated restriction of local meter history",
            "dates": PERIODS,
            "target_stride_days": 5,
            "issue": "16:30 Europe/London on D-1",
            "comparison": "same observed slots or complete days across all history budgets and methods",
            "interval_and_familiar_control": "each history budget's own eligible cases",
            "uncertainty": "paired trust-cluster percentile bootstrap, 2000 draws",
        },
        "target_dates": {name: len(origins) for name, origins in periods.items()},
        "cohort": records(selection["cohort_flow"]),
        "trust_availability": records(selection["trust_availability"]),
        "site_availability": records(selection["cohort_availability"]),
        "heldout_results": records(result["summary"]),
        "subgroup_results": records(subgroups),
        "trusts_absent_from_original_benchmark": records(new_trusts[new_trusts.scope == "all"]),
        "own_history_eligibility": records(native),
        "source_calibrated_intervals": records(uncertainty),
        "familiar_trust_control": records(pd.DataFrame(controls)),
        **(extra or {}),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def run(stage, output, workers=3, threads=3):
    from .trust_transfer_models import load_transfer_weather, run_chronos, run_chronos_covariates

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    panel = load_transfer_panel()
    periods = schedule(panel)
    kw = panel.actual * 2
    all_origins = [o for split in periods.values() for o in split]
    weather_bundle = None
    if stage in ("all", "pooled", "chronos", "peaks"):
        weather_bundle = load_transfer_weather(kw, all_origins)
    if stage in ("all", "pooled"):
        run_pooled(panel, periods, output, workers, threads, weather_bundle=weather_bundle)
    if stage in ("all", "chronos"):
        dates = periods["calibrate"] + periods["test"]
        for w in WINDOWS:
            elig_w = case_eligibility(panel, dates, (w,))
            run_chronos(kw, elig_w, output, windows=(w,))
            run_chronos_covariates(kw, elig_w, output, windows=(w,), weather_bundle=weather_bundle)
    if stage in ("all", "peaks"):
        from .trust_transfer_peak import direct_peak_predictions

        fit, test = periods["fit"] + periods["select"], periods["test"]
        peak = pd.concat(
            [
                direct_peak_predictions(
                    kw,
                    panel.cohort.loc[kw.columns, "trust_id"],
                    fit,
                    test,
                    case_eligibility(panel, fit + test, (w,)),
                    (w,),
                    forecast_weather=weather_bundle,
                )
                for w in WINDOWS
            ],
            ignore_index=True,
        )
        peak.to_parquet(output / "direct_peaks.parquet", index=False)
    if stage in ("all", "score"):
        run_score(panel, periods, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["pooled", "chronos", "peaks", "score", "all"], default="all"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    run(args.stage, args.output, args.workers, args.threads)
