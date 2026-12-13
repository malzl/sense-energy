"""Reproduce the two new foundation-model comparisons on the stored NHS forecast schedules.

From the repository root, with the published archives and model weights available locally:
    .venv/bin/python code/scripts/research_scope/foundation_suite.py

Pass --study to run a single study. Each model interpreter is configured in poc.yaml.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from foundation_benchmark import run as benchmark
from foundation_checks import run as check_meters_and_dates
from foundation_record_scores import run as record_scores
from foundation_report import run as report
from foundation_traffic import run as traffic
from foundation_transfer import run as transfer
from plot_foundation_transfer import run as figure

from sense_energy.config import REPORTS_DIR, load_config
from sense_energy.experiments import poc, reconciliation, runner

HERE = Path(__file__).resolve().parent
MODELS = ("timestral", "t0gamma")
STUDIES = (
    "transfer",
    "benchmark",
    "hierarchy",
    "origins",
    "probes",
    "archive",
    "members",
    "representations",
    "external",
    "anatomy",
    "report",
)


def run(studies):
    cfg = load_config("code/configs/experiments/poc.yaml")
    out = REPORTS_DIR / "foundation_comparison"
    out.mkdir(parents=True, exist_ok=True)

    def launch(script, *args):
        subprocess.run([sys.executable, str(HERE / f"{script}.py"), *map(str, args)], check=True)

    def external(script, *args):
        launch("foundation_runtime", script, *args)

    if "transfer" in studies:
        transfer()
        figure()
    if "benchmark" in studies or "hierarchy" in studies:
        levels = (
            ["site"]
            if "hierarchy" not in studies
            else ["site", "meter", "trust", "region", "total"]
        )
        for level in levels:
            spec = {**cfg, "level": level}
            names = [
                m + s
                for m in MODELS
                for s in (("", "_ifs", "_era5") if level == "site" else ("", "_ifs"))
            ]
            for name in names:
                if not (poc.outputs_dir(spec) / f"forecasts_{name}.parquet").exists():
                    runner.run_models(spec, [name])
            benchmark(level)
        if "hierarchy" in studies:
            reconciliation.run(cfg, [m + s for m in MODELS for s in ("", "_ifs")])
    for model in MODELS:
        if "transfer" in studies:
            external("foundation_trust_curves", model)
        if "external" in studies:
            external("foundation_esdf", model)
        if "members" in studies:
            for part in ("members", "split"):
                external("foundation_weather", model, "--full", "--part", part)
            launch("foundation_members", model)
        if "representations" in studies:
            external("foundation_embeddings", model)
            launch("foundation_embeddings", model, "--score")
        if "anatomy" in studies:
            launch("foundation_anatomy", model)
            external("foundation_latency", model)
        if "origins" in studies:
            external("foundation_origins", model)
            external("foundation_footfall", model)
        if "probes" in studies:
            external("foundation_weather", model)
            external("foundation_cross", model)
            external("foundation_cross", model, "--chp-strata")
            for probe in ("mobility", "intraday", "context", "plant"):
                external("foundation_probes", model, probe)
        if "archive" in studies:
            for weather in ("none", "ifs"):
                name = f"{model}_{weather}"
                path = out / f"record_{name}.parquet"
                if not path.exists():
                    external("foundation_record", model, weather)
                record_scores(name)
                launch("foundation_record_detail", name)
                traffic(model, weather)
                launch(
                    "calibrate_intervals",
                    "--forecasts",
                    path,
                    "--output-dir",
                    out / f"intervals_{name}",
                )
                if weather == "ifs":
                    if (out / f"{model}_full_split_weather.csv").exists():
                        launch("foundation_record_detail", name, "split")
                    external("foundation_intraday", model, "chronos_ifs")
                    launch(
                        "intraday_battery",
                        "--forecasts",
                        out / f"intraday_{model}_chronos_ifs.parquet",
                        "--output",
                        out / f"dispatch_{model}_chronos_ifs",
                    )
                    external("foundation_intraday", model, weather)
                    launch(
                        "intraday_battery",
                        "--forecasts",
                        out / f"intraday_{name}.parquet",
                        "--output",
                        out / f"dispatch_{name}",
                    )
    if "report" in studies:
        for level in ("site", "meter", "trust", "region", "total"):
            runner.score_all({**cfg, "level": level})
        launch("foundation_status", "--save")
        check_meters_and_dates()
        report()
        launch("foundation_atlas")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", action="append", choices=STUDIES)
    run(parser.parse_args().study or STUDIES)
