"""Runs study N (PROTOCOL.md) with a fixed number of single-thread workers. Finished parts are skipped.

    taskset -c 20-23 nf/bin/python library_queue.py quick --workers 4      # DLinear on both datasets, NHITS on traffic
    taskset -c 20-23 nf/bin/python library_queue.py slow --workers 4       # PatchTST on both datasets
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import library_example as L

SEARCHES = range(1, 11)
CROSSFIT = {"DLinear": 10, "NHITS": 10, "PatchTST": 5}  # searches whose choice is cross-fitted
PARTS = {"quick": (("DLinear", "load"), ("DLinear", "traffic"), ("NHITS", "traffic")), "slow": (("PatchTST", "load"), ("PatchTST", "traffic"))}


def tasks(part):
    """(command, file needed, file made) in the order of their start. The cross-fitted searches come first."""
    out = []
    for early in (True, False):
        for seed in SEARCHES:
            for network, data in PARTS[part]:
                if (seed <= CROSSFIT[network]) != early:
                    continue
                where, options = L.folder(network, data), ["--network", network, "--data", data]
                found = where / f"search_{seed}.json"
                out.append((["search", str(seed), *options], None, found))
                out.append((["validate", str(seed), *options], found, where / f"validate_{seed}.json"))
                if early:
                    out += [(["fit", str(seed), *options, "--spacing", str(k), "--fold", str(f)], found, where / f"fit_{seed}_{k}_{f}.csv")
                            for k in (24, 1) for f in range(L.FOLDS)]
    return out


def ready(waiting):
    """Position of the first task whose input exists."""
    return next((i for i, (_, needs, _) in enumerate(waiting) if needs is None or needs.exists()), None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=tuple(PARTS))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    env = {**os.environ, "SEARCH_CPUS": "1", **{f"{k}_NUM_THREADS": "1" for k in ("OMP", "MKL", "OPENBLAS")}}
    waiting = [t for t in tasks(a.part) if not t[2].exists()]
    running, failed, last = {}, [], 0.0
    logs = L.OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(len(waiting), "tasks", time.strftime("%d %b %H:%M:%S"), flush=True)
    while waiting or running:
        for proc in [q for q in running if q.poll() is not None]:
            task, begun = running.pop(proc)
            good = proc.returncode == 0 and task[2].exists()
            print("done  " if good else "FAILED", *task[0], f"{(time.time() - begun) / 60:.1f} min", time.strftime("%H:%M:%S"), flush=True)
            if not good:
                failed.append(task[0])
        waiting = [t for t in waiting if not (t[1] and not t[1].exists() and any(f == ["search", *t[0][1:6]] for f in failed))]
        i = ready(waiting) if len(running) < a.workers else None
        if i is not None and (waiting[i][0][0] != "search" or time.time() - last > 15):  # two local clusters must not start at once
            task = waiting.pop(i)
            if task[0][0] == "search":
                last = time.time()
            with (logs / f"{task[2].parent.name}_{task[2].stem}.log").open("w") as log:
                proc = subprocess.Popen([sys.executable, "-B", str(Path(__file__).with_name("library_example.py")), *task[0]], stdout=log, stderr=log, env=env)
            running[proc] = task, time.time()
        else:
            time.sleep(1)
    print("failed:", failed, time.strftime("%d %b %H:%M:%S"), flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
