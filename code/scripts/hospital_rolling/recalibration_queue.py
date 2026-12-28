"""Resume every private arm at each actual issue slot, including late upstream arrivals."""

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from cadence_scores import CACHE, SITE
from cpu_residuals import ARMS
from dispatch import DAILY
from recalibrate import PUBLIC, ROOT, VISITS

KEYS = list(DAILY) + ["cpu_" + k for k in ARMS]
SLOTS = (0, 24, 12, 36)
HERE = Path(__file__).parent


def status(key, offset):
    tag = f"{key}_{offset:02d}"
    if (ROOT / (tag + ".npz")).exists():
        return "scored"
    if not (SITE / f"{key}_1440.npz").exists():
        return "waiting_for_daily"
    if not key.startswith("cpu_"):
        total = 61 if key in VISITS else 399
        if sum(1 for _ in (CACHE / key).glob(f"*/{offset:02d}.npz")) != total:
            return "waiting_for_forecasts"
    return "ready"


def launch(name, cmd):
    with open(ROOT / (name + ".log"), "a") as out:
        return subprocess.Popen([sys.executable, "-u", *cmd], stdout=out, stderr=subprocess.STDOUT)


def run(workers, once):
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "queue.lock", "a") as lock:
        process(workers, once, lock)


def process(workers, once, lock):
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = {}
    failed = set()
    reported = 0
    report = None
    last = 0.0
    while True:
        for which, job in list(jobs.items()):
            if job.poll() is not None:
                if job.returncode:
                    failed.add(which)
                print(which, "exit", job.returncode, flush=True)
                del jobs[which]
        rows = []
        free = shutil.disk_usage(ROOT).free
        for offset in SLOTS:
            for key in KEYS:
                name = (key, offset)
                state = status(key, offset)
                if name in failed:
                    state = "failed"
                elif name in jobs:
                    state = "running"
                elif (
                    state == "ready" and len(jobs) < workers and free > (15 + workers * 0.2) * 2**30
                ):
                    jobs[name] = launch(
                        f"{key}_{offset:02d}",
                        [HERE / "recalibrate.py", key, "--offset", str(offset)],
                    )
                    state = "running"
                    print("start", key, offset, flush=True)
                rows.append(
                    dict(
                        key=key,
                        panel="visits" if key in VISITS else "main",
                        offset=offset,
                        issue=("16:30", "22:30", "04:30", "10:30")[offset // 12],
                        state=state,
                    )
                )
        df = pd.DataFrame(rows)
        path = PUBLIC / "progress.csv"
        df.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        scored = int(df.state.eq("scored").sum())
        done = scored == len(df)
        if report is not None and report.poll() is not None:
            if report.returncode:
                print("Report failure, see aggregate.log", flush=True)
                reported = 0
            report = None
        if report is None and scored > reported and (done or time.time() - last >= 600):
            report = launch("aggregate", [HERE / "recalibration_report.py"])
            reported = scored
            last = time.time()
        if not jobs and (
            done
            or once
            or free <= (15 + workers * 0.2) * 2**30
            or df.state.isin(["failed", "scored"]).all()
        ):
            if report is not None:
                report.wait()
            print(df.state.value_counts(), flush=True)
            return
        time.sleep(20 if not jobs else 8)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--once", action="store_true")
    run(**vars(parser.parse_args()))
