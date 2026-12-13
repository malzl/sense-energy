"""Summarise the artifacts on disk and distinguish scored, partial and unrun comparisons."""

import json
import sys

import pandas as pd
import pyarrow.parquet as pq

from sense_energy.config import REPORTS_DIR


def status():
    out = REPORTS_DIR / "foundation_comparison"
    models = {}
    for m in ("timestral", "t0gamma"):

        def exists(rel):
            return (out / rel).is_file()

        runs = {}
        for variant in ("", "_ifs", "_era5"):
            runs["91-site benchmark" + (variant or "_history")] = (
                REPORTS_DIR / f"poc/forecasts_{m}{variant}.parquet"
            ).exists()
        runs["trust_transfer"] = all(exists(f"{m}_{w}w.parquet") for w in (2, 6, 12)) and exists(
            "transfer_summary.csv"
        )
        for tag, fn in {
            "visitor_origins": "visitor_origins.json",
            "annual_origin_overlap": "overlap_footfall.json",
            "campus_visits": "mobility_paired.csv",
            "context_length": "context_scores.csv",
            "plant_schedule": "plant_scores.csv",
            "joint_inference": "joint_scores.csv",
            "issue_time": "intraday_scores.csv",
            "51_member_weather_pilot": "pilot_weather.csv",
        }.items():
            runs[tag] = exists(f"{m}_{fn}")
        for level in ("meter", "trust", "region", "total"):
            runs[f"{level}_base_and_ifs"] = all(
                (REPORTS_DIR / f"poc_{level}/forecasts_{m}{suffix}.parquet").exists()
                for suffix in ("", "_ifs")
            )
        for tag, path in {
            "complete_51_member_benchmark": f"{m}_member_spread_skill.csv",
            "complete_split_weather": f"{m}_full_split_weather.csv",
            "ESDF_Europe_and_PJM": f"{m}_esdf_comparison.csv",
            "original_meter_delay_0_24_48h": f"{m}_meter_latency.json",
            "JEPA_frozen_embeddings_ridge": f"{m}_embedding_ridge.csv",
            "JEPA_frozen_embeddings_TabPFN": f"{m}_embedding_tabpfn.csv",
            "JEPA_site_classes_and_clusters": f"{m}_embedding_classes.csv",
            "site_heat_and_latent_PFN_comparator": f"anatomy_{m}/latent_pfn_comparison.csv",
            "issue_time_and_battery": f"anatomy_{m}/issue_value.csv",
            "error_anatomy_and_planning_quantiles": f"anatomy_{m}/battery_quantiles.csv",
            "heldout_trust_direct_aggregate_curves": f"{m}_trust_curve_summary.csv",
            "joint_sites_stratified_by_CHP": f"{m}_joint_chp_strata_scores.csv",
            "heldout_site_subgroups": "transfer_subgroups.csv",
            "two_hour_updates_fixed_Chronos_day_ahead": f"dispatch_{m}_chronos_ifs/intraday_battery_summary.csv",
            "matched_split_weather_contrasts": f"detail_{m}_ifs/split_differences.csv",
            "fixed_and_refitted_supervised_comparators": f"detail_{m}_ifs/retrain_sites.csv",
        }.items():
            runs[tag] = exists(path)
        recon = REPORTS_DIR / "poc_hierarchy/reconciliation.csv"
        runs["hierarchy_reconciliation"] = recon.exists() and {m, m + "_ifs"} <= set(
            pd.read_csv(recon, usecols=["model"]).model
        )
        archive = {}
        for w in ("none", "ifs"):
            prefix = f"record_{m}_{w}"
            files = sorted((out / prefix).glob("*.parquet"))
            archive[w] = dict(
                chunks_completed=len(files),
                chunks_expected=87,
                forecast_rows=pq.ParquetFile(out / f"{prefix}.parquet").metadata.num_rows
                if exists(f"{prefix}.parquet")
                else None,
                native_and_online_interval_rules=exists(f"detail_{m}_{w}/interval_over_time.csv"),
                special_day_correction=exists(f"detail_{m}_{w}/special_all.csv"),
                matched_extreme_days=exists(f"detail_{m}_{w}/daily_kinds_value.csv"),
                period_scores=exists(f"periods_{m}_{w}.csv"),
                extremes=exists(f"extremes_{m}_{w}.csv"),
                battery=exists(f"battery_{m}_{w}.csv"),
                dft_and_webtris=exists(f"traffic_{m}_{w}.json"),
                collisions=exists(f"collisions_{m}_{w}.json"),
                interval_calibration=exists(f"intervals_{m}_{w}/results.csv"),
            )
        runs["two_hour_updates_and_dispatch"] = exists(
            f"dispatch_{m}_ifs/intraday_battery_summary.csv"
        )
        models[m] = dict(
            completed=runs,
            record=archive,
            full_weather_progress={
                "benchmark_origins_completed": len(
                    list((out / f"{m}_full_members_weather_chunks").glob("members_*.parquet"))
                ),
                "benchmark_origins_total": 69,
                "members_per_issue": 51,
                "split_chunks_completed": len(
                    list((out / f"{m}_full_split_weather_chunks").glob("split_*.parquet"))
                ),
                "split_chunks_total": 21,
            },
        )
    result = dict(
        models=models,
        inference=dict(
            runtime="PyTorch 2.5.1, CUDA bfloat16 autocast",
            timestral=dict(
                package="timestral 1.0.0",
                package_commit="a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff",
                weights="mistralai/Timestral-209M",
                revision="9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
                symmetric_averaging=True,
                clip_nonnegative=True,
            ),
            t0gamma=dict(
                package="tfc-t0 0.6.1",
                weights="theforecastingcompany/t0-gamma",
                revision="fef67abad3eed4f227c7b536a6e8ee4e9ab1080d",
                symmetric_averaging=False,
                clip_nonnegative=False,
            ),
        ),
        weather_member_pilot="Three fixed Exeter sites on the first, middle and last 91-site benchmark issues. All 51 members. The separate full run uses 91 sites and all benchmark dates.",
        transfer_external_validity="New weights released after all evaluation issues. Retrospective checkpoint comparison; meter receipt and training-set overlap unverified.",
        model_specific="Each frozen checkpoint already forecasts without site IDs or recipient training. The supervised LightGBM site-ID/ERIC/retraining controls and trained JEPA/latent-PFN weights remain their own comparators. Static CHP information in native joint groups is represented by subgroup membership; exact site-owned continuous-share channels are unavailable in a shared group.",
        model_independent="Meter enrollment, traffic and collision matching, and battery physics reuse the existing study definitions.",
    )
    return result


if __name__ == "__main__":
    result = json.dumps(status(), indent=2) + "\n"
    if "--save" in sys.argv:
        (REPORTS_DIR / "foundation_comparison/run_status.json").write_text(result)
    else:
        print(result, end="")
