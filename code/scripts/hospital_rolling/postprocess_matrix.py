"""Resumable secondary CPU queue and public inventory of requested calibration jobs."""

import argparse
import fcntl
import os
import shutil
import time

import pandas as pd
from frozen import SPECS, information
from models import EXTERNAL
from recalibration_queue import HERE, KEYS, PUBLIC, ROOT, SLOTS, VISITS, launch

ORDER = [
    "solar",
    "temperature",
    "flag",
    "c2",
    "cpu_uni",
    "large",
    "cpu_solar",
    "cpu_control",
    "cpu_calendar",
    "cpu_joint",
    "cpu_lastweek",
    "cpu_sarima",
    "visit",
    "visits",
]
ALL = ORDER + [k for k in KEYS if k not in ORDER]
CPU_INPUTS = ["cpu_" + k for k in EXTERNAL if k not in ("normal", "combined")] + [
    "cpu_joint",
    "cpu_visit",
    "cpu_visits",
    "cpu_stale",
]
GPU_INPUTS = [k for k in ALL if k in SPECS and "temp" in information(None, SPECS[k][2])]
assert len(ALL) == 54 and len(set(ALL)) == 54
assert set(CPU_INPUTS + GPU_INPUTS) <= set(ALL)


def run(workers):
    with open(ROOT / "second_stage.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        loop(workers)


def loop(workers):
    failed = set()
    jobs = {}
    prev = -1
    last = 0.0
    summary = None
    while True:
        rows = []
        for which, job in list(jobs.items()):
            if job.poll() is not None:
                if job.returncode:
                    failed.add(which)
                print("exit", which, job.returncode, flush=True)
                del jobs[which]
        ready = [[], []]
        for u in SLOTS:
            for k in ALL:
                for variant in ["original", "site_emos"]:
                    weather = variant == "site_emos"
                    if weather and k not in CPU_INPUTS + GPU_INPUTS:
                        continue
                    label = ("emos_" if weather else "") + k
                    name = f"{label}_{u:02d}"
                    first = (ROOT / (name + ".npz")).exists()
                    second = (ROOT / "learned" / (name + ".npz")).exists()
                    if second and first:
                        status = "complete"
                    elif name in jobs:
                        status = "running"
                    elif name in failed:
                        status = "failed"
                    elif weather and k in GPU_INPUTS:
                        status = "waiting_for_gpu"
                    elif not (ROOT / f"{k}_{u:02d}.npz").exists():
                        status = "waiting_for_original"
                    else:
                        status = "ready"
                        script = (
                            "temperature_replay.py" if weather else "conditional_calibration.py"
                        )
                        ready[int(weather)].append((name, [HERE / script, k, "--offset", str(u)]))
                    rows.append(
                        dict(
                            key=k,
                            panel="visits" if k in VISITS else "main",
                            temperature=variant,
                            offset=u,
                            issue=("16:30", "22:30", "04:30", "10:30")[u // 12],
                            basic=first,
                            learned=second,
                            status=status,
                        )
                    )
        df = pd.DataFrame(rows)
        path = PUBLIC / "matrix.csv"
        df.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        free = shutil.disk_usage(ROOT).free
        while len(jobs) < workers and any(ready) and free > 16 * 2**30:
            # One in-memory variant consumes at most 4.3 GB. Keep the two branches moving.
            wx = sum(x.startswith("emos_") for x in jobs)
            if wx >= 2 and not ready[0]:
                break
            kind = int(bool(ready[1]) and (wx < 1 or not ready[0]))
            name, cmd = ready[kind].pop(0)
            print("start", name, flush=True)
            jobs[name] = launch("post_" + name, cmd)
        n = int(df.learned.sum() + df.basic.sum())
        if summary is not None and summary.poll() is not None:
            print("Tables", summary.returncode, flush=True)
            if summary.returncode:
                prev = -1
            summary = None
        if summary is None and prev != n and (time.time() - last >= 420 or df.learned.all()):
            summary = launch("report_secondary", [HERE / "recalibration_report.py"])
            prev = n
            last = time.time()
        if not jobs and (df.learned.all() or free < 16 * 2**30):
            if summary:
                summary.wait()
            return
        time.sleep(20)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
