"""Replay only the fixed development pilots from the original local SENSE file."""

from __future__ import annotations

import argparse
import os
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pilot_inputs import check, paths

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "results/experiments/icml_2027/rebuilt"
BOLT = {
    "exposure": (103,),
    "dose": (103, 226),
    "crops": (103,),
    "origins": (103,),
    "withheld": (103,),
}
JOBS = {
    f"{pilot}-{source}-{seed}": (
        pilot,
        "--source",
        source,
        "--seed",
        str(seed),
        "--lr",
        "0.0001",
        "--threads",
        "3",
    )
    for pilot, seeds in BOLT.items()
    for seed in seeds
    for source in ("sense", "uci")
}
# alternate.run() uses both sources sequentially, four threads and seed 103.
JOBS["alternate"] = ("alternate",)


def worker(job, out):
    """Set module bindings before any original pilot imports experiments.panel."""
    import experiments
    import pyarrow
    import raw_sense

    pyarrow.set_cpu_count(4 if job == "alternate" else 3)
    panel = experiments.panel
    load = raw_sense.load
    local = Path(os.getenv("SENSE_RAW", raw_sense.RAW)).expanduser()

    def development(source):
        if source not in ("sense", "uci"):
            raise ValueError("This runner supports only the two development panels")
        return panel(source, final=False, raw=True)

    raw_sense.load = lambda: load(local)
    experiments.panel = development
    experiments.OUT = out
    name, *flags = JOBS[job]
    script = str(HERE / f"{name}.py")
    sys.argv = [script, *flags]
    runpy.run_path(script, run_name="__main__")


def run(job, out):
    env = os.environ.copy()
    env.update({k: str(v) for k, v in paths().items()})
    env.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_VISIBLE_DEVICES="0",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        OMP_NUM_THREADS="4" if job == "alternate" else "3",
    )
    print("Starting", job, flush=True)
    cmd = [sys.executable, str(HERE / "rebuild_pilots.py"), "--worker", job, "--out", str(out)]
    subprocess.run(cmd, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--only", nargs="+", choices=list(JOBS), default=list(JOBS))
    parser.add_argument(
        "--plan", action="store_true", help="Print the job list without loading data or models"
    )
    parser.add_argument("--worker", choices=list(JOBS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    jobs = list(dict.fromkeys(args.only))
    if args.plan:
        for job in jobs:
            print(
                job, *JOBS[job], "both sources, seed 103, 4 threads" if job == "alternate" else ""
            )
        return
    if args.worker:
        worker(args.worker, args.out)
        return
    inputs = []
    if any(job != "alternate" for job in jobs):
        inputs.append("bolt")
    if "alternate" in jobs:
        inputs.append("ttm")
    if any(job == "alternate" or "-uci-" in job for job in jobs):
        inputs.append("uci")
    check(inputs)
    if any(job == "alternate" or "-sense-" in job for job in jobs):
        from raw_sense import RAW

        if not Path(os.getenv("SENSE_RAW", RAW)).expanduser().is_file():
            parser.error("Provide the original local delivery via SENSE_RAW (see INPUTS.md)")
    out = args.out.expanduser().absolute()
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda job: run(job, out), jobs))


if __name__ == "__main__":
    main()
