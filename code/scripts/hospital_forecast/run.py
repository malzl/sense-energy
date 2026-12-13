"""Reproduce the two forecasting cohorts and their report from the local data and checkpoints.

Run from the checkout with .venv/bin/python code/scripts/hospital_forecast/run.py.
The external checkpoint interpreters are resolved from the project's PoC configuration.
CUDA_VISIBLE_DEVICES can restrict the replay to an available local GPU.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from sense_energy.config import DATA_DIR, PROJECT_ROOT, load_config
from sense_energy.experiments.external import interpreter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--supplement-only",
        action="store_true",
        help="Use existing point forecasts to reproduce spatial and distributional analyses.",
    )
    mode.add_argument(
        "--copula-only",
        action="store_true",
        help="Reproduce the joint scenario study using archived test quantiles.",
    )
    mode.add_argument(
        "--horizons-only",
        action="store_true",
        help="Extend existing cohort panels, day-ahead quantiles and copula histories to 14 days.",
    )
    mode.add_argument(
        "--engineering-only",
        action="store_true",
        help="Replay feature engineering and calibration from the completed horizon and UKHSA archives.",
    )
    mode.add_argument(
        "--chronos-internals-only",
        action="store_true",
        help="Audit the pinned Chronos-2 checkpoint using the completed local horizon archives.",
    )
    mode.add_argument(
        "--special-days-only",
        action="store_true",
        help="Replay every day in both test periods and score special, proximity and ordinary days.",
    )
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    config = load_config("code/configs/experiments/poc.yaml")
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["OPENBLAS_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory() as temp:
        env.setdefault("MPLCONFIGDIR", temp)

        def run(script, *args, python=sys.executable):
            subprocess.run(
                [python, str(directory / script), *args], cwd=PROJECT_ROOT, env=env, check=True
            )

        if args.special_days_only:
            for script in [
                "special_day_calendar.py",
                "special_day_daily.py",
                "special_day_trees.py",
                "special_day_scores.py",
                "special_day_pairs.py",
                "special_day_dense_scores.py",
                "special_day_matched.py",
                "special_day_peaks.py",
                "special_day_peak_pairs.py",
                "special_day_tail_probe.py",
                "special_day_report.py",
            ]:
                run(script)
            return

        if args.chronos_internals_only:
            for script in [
                "chronos_internal_site.py",
                "chronos_internal_centres.py",
                "chronos_internal_holidays.py",
                "chronos_internal_mask.py",
                "chronos_internal_probes.py",
                "chronos_internal_prefix.py",
            ]:
                run(script)
            for script in ["chronos_internal_planning.py", "chronos_internal_trust.py"]:
                run(script, "main", "mobility")
            run("chronos_internal_guide.py")
            run("chronos_internal_report.py")
            return

        if args.engineering_only:
            run("engineered_surveillance.py")
            run("engineered_spatial.py", "main", "mobility")
            run("engineered_weather.py")
            run("engineered_visits.py")
            run("engineered_calibration.py", "main", "mobility")
            run("engineered_calibration_joint.py", "main", "mobility")
            run("engineered_weather_ecc.py", "main", "mobility")
            run("engineered_stack.py")
            run("engineered_diagnostics.py")
            run("engineered_report.py")
            return

        if args.horizons_only:
            run("horizon_weather.py")
            run("horizon_baselines.py")
            for family in ["chronos2", "t0gamma", "timestral"]:
                python = (
                    sys.executable
                    if family == "chronos2"
                    else interpreter(config["external_models"][family])
                )
                run("horizon_foundation.py", family, python=python)
            run("horizon_covariates.py")
            run("horizon_score.py")
            run("horizon_joint.py")
            run("horizon_planning.py", "main", "mobility")
            run("horizon_comparisons.py")
            run("horizon_peak_reference.py")
            run("horizon_report.py")
            return

        if not args.supplement_only and not args.copula_only:
            for script in [
                "design.py",
                "classical.py",
                "harmonic_sarima.py",
                "trees.py",
                "tiny_timexer.py",
            ]:
                run(script)
            run("foundation.py", "chronos2")
            for family in ["t0gamma", "timestral"]:
                run("foundation.py", family, python=interpreter(config["external_models"][family]))
            run("score.py")
            run("report.py")
        if not args.copula_only:
            archive = DATA_DIR / "external/ukhsa_weekly/manifest.csv"
            run("surveillance.py", *([] if archive.exists() else ["--fetch"]))
            for mode in ["bayes", "graph", "resp", "wave"]:
                run("spatial.py", mode)
            run("graph_network.py")
            run("quantile_baselines.py")
            run("foundation.py", "chronos2", "--distribution")
            for family in ["t0gamma", "timestral"]:
                run(
                    "foundation.py",
                    family,
                    "--distribution",
                    python=interpreter(config["external_models"][family]),
                )
            run("uncertainty.py")
            run("aggregate_probability.py")
            run("extended_report.py")
        for family in ["chronos2", "t0gamma", "timestral"]:
            python = (
                sys.executable
                if family == "chronos2"
                else interpreter(config["external_models"][family])
            )
            run("foundation.py", family, "--copula-history", python=python)
        run("copula.py")
        run("copula.py", "--sensitivity")
        run("copula_pairs.py")
        run("copula_tails.py")
        run("copula_report.py")


if __name__ == "__main__":
    main()
