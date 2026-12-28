"""Resumable calibration and temporal dependence jobs, in a separate CPU queue."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from demand_copulas import run as score_paths
from isotonic_demand import evaluate
from isotonic_source import PRIVATE, inputs, read
from postprocess_matrix import ALL, CPU_INPUTS, GPU_INPUTS, SLOTS
from recalibrate import PUBLIC, ROOT


def job(key, offset, stage):
    a, p, _ = inputs(key, offset)
    q = read(key, offset, a, p)
    if stage == "first":
        evaluate(key, offset, q)
        score_paths(key, offset, 0, q)
    else:
        for i in [1, 7, 2, 3, 4, 5, 6]:
            score_paths(key, offset, i, q)


def child(name, cmd):
    with open(PRIVATE / (name + ".log"), "a") as out:
        return subprocess.Popen([sys.executable, "-u", *cmd], stdout=out, stderr=subprocess.STDOUT)


def manage(workers):
    names = ALL + ["emos_" + k for k in CPU_INPUTS + GPU_INPUTS]
    names.remove("cpu_uni")
    names.append("cpu_uni")
    assert len(set(names)) == 84
    active = {}
    errors = set()
    last_report = 0
    last_count = -1
    reporter = None
    while True:
        for target, proc in list(active.items()):
            if proc.poll() is not None:
                print("Exit", target, proc.returncode, flush=True)
                if proc.returncode:
                    errors.add(target)
                del active[target]
        candidates = []
        rows = []
        for u in SLOTS:
            for k in names:
                stem = f"{k}_{u:02d}"
                original = (ROOT / (stem + ".npz")).exists()
                iso = (PRIVATE / "isotonic" / (stem + ".npz")).exists()
                civil = (PRIVATE / "paths" / (stem + "_0.npz")).exists()
                rolling = sum((PRIVATE / "paths" / f"{stem}_{w}.npz").exists() for w in range(1, 8))
                stage = "rolling" if iso and civil else "first"
                if stem in errors:
                    state = "failed"
                elif iso and civil and rolling == 7:
                    state = "complete"
                elif stem in active:
                    state = "running"
                elif not original:
                    state = "waiting_for_source"
                else:
                    state = "ready"
                    candidates.append(
                        (int(stage == "rolling"), SLOTS.index(u), names.index(k), stem, k, u, stage)
                    )
                rows.append(
                    dict(
                        key=k,
                        offset=u,
                        issue=("16:30", "22:30", "04:30", "10:30")[u // 12],
                        source=original,
                        isotonic=iso,
                        next_date=civil,
                        elapsed_days=rolling,
                        status=state,
                    )
                )
        df = pd.DataFrame(rows)
        report = PUBLIC / "dependence_progress.csv"
        df.to_csv(report.with_suffix(".tmp"), index=False)
        report.with_suffix(".tmp").replace(report)
        free = shutil.disk_usage(ROOT).free
        for _, _, _, stem, k, u, stage in sorted(candidates):
            if len(active) >= workers or free < 16 * 2**30:
                break
            print("Start", stem, stage, flush=True)
            active[stem] = child(stem, [__file__, "--key", k, "--offset", str(u), "--stage", stage])
        count = int(df.isotonic.sum() + df.next_date.sum() + df.elapsed_days.sum())
        finished = (df.status == "complete").all()
        if reporter is not None and reporter.poll() is not None:
            print("Report exit", reporter.returncode, flush=True)
            if reporter.returncode:
                last_count = -1
            reporter = None
        if (
            reporter is None
            and (time.time() - last_report > 600 or finished)
            and count != last_count
        ):
            reporter = child("report", [Path(__file__).with_name("dependence_report.py")])
            last_count = count
            last_report = time.time()
        if not active and (
            finished or free < 16 * 2**30 or df.status.isin(["complete", "failed"]).all()
        ):
            if reporter:
                reporter.wait()
            break
        time.sleep(30)


if __name__ == "__main__":
    os.umask(0o077)
    PRIVATE.mkdir(exist_ok=True, mode=0o700, parents=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--key")
    parser.add_argument("--offset", type=int, default=0, choices=SLOTS)
    parser.add_argument("--stage", choices=["first", "rolling"], default="first")
    args = parser.parse_args()
    if args.key:
        job(args.key, args.offset, args.stage)
    else:
        with open(PRIVATE / "queue.lock", "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manage(args.workers)
