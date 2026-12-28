"""Run selection and refitting without loading test inputs. See REPRODUCTION.md."""

import argparse
import fcntl
import hashlib
import itertools
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def worker(job):
    task, stage, loss, width, floor, seed = job
    import temporal_selection as m

    if not getattr(m, "_threads_set", False):
        m.configure()
        m._threads_set = True
    if stage == "train":
        m.train_model(task, loss, width, floor, seed)
    else:
        m.refit(task, loss, seed)
    return job


def fit_grid(task, jobs, stage, resume):
    source = Path(__file__).resolve().parent
    os.environ["SPANS_SLOTS"] = str(
        np.load(source / "local" / task / "train/y.npy", mmap_mode="r").shape[1]
    )
    import temporal_selection as m

    poolctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    if stage == "select":
        m.prepare(task)
        grid = list(itertools.product([task], ["train"], m.FAMILIES, m.WIDTHS, m.FLOORS, m.SEEDS))
        if resume:
            # Only use after an interrupted selection on identical panels
            # and with unchanged model code. Refit incomplete files.
            def complete(row):
                _, _, obj, width, floor, seed = row
                path = m.folder(task) / f"val_{obj}_{width}_{floor}_{seed}.csv"
                if not path.is_file():
                    return False
                d = m.pd.read_csv(path)
                return (
                    len(d) == len(m.WEIGHTS) * len(m.EPOCHS)
                    and d.task.eq(task).all()
                    and d.seed.eq(seed).all()
                    and d.width.eq(width).all()
                    and d.floor.eq(floor).all()
                    and d.loss.eq(obj).all()
                    and np.isfinite(d.use).all()
                    and set(zip(d.epoch, d.weight, strict=True))
                    == set(itertools.product(m.EPOCHS, m.WEIGHTS))
                )

            grid = [row for row in grid if not complete(row)]
            print(len(grid), "validation fits remaining", flush=True)
            if not grid:
                m.choose(task)
                return
    else:
        grid = list(itertools.product([task], ["refit"], m.FAMILIES, [0], [0], m.SEEDS))
    # Run the longer fits first. Ordering does not change initial weights
    # or minibatches because every fit sets its own seed.
    grid.sort(key=lambda z: (z[2] == "nested", z[3]), reverse=True)
    start = time.monotonic()
    with poolctx.Pool(min(jobs, len(grid))) as pool:
        for i, k in enumerate(pool.imap_unordered(worker, grid), 1):
            print(k, i, len(grid), round(time.monotonic() - start, 1), flush=True)
    if stage == "select":
        m.choose(task)


def run(task, jobs, stage, resume=False):
    root = Path(__file__).resolve().parent
    os.environ["SPANS_SLOTS"] = str(
        np.load(root / "local" / task / "train/y.npy", mmap_mode="r").shape[1]
    )
    import temporal_selection as m

    directory = m.folder(task)
    choice = m.OUT / f"validation_choice_{task}.csv"
    files = [
        root / name for name in ("temporal_selection.py", "fit.py", "peak_spans.py", "score.py")
    ]
    files += [
        root / "local" / task / "train" / name
        for name in ("index.csv", "label.npy", "daily.npy", "alt.npy", "x.npy", "y.npy")
    ]
    if stage == "refit":
        files.append(choice)
    sha = hashlib.sha256()
    for path in files:
        with path.open("rb") as f:
            while chunk := f.read(2**20):
                sha.update(chunk)
    digest = sha.hexdigest()
    marker = directory / (stage + ".sha256")
    with (directory / (stage + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists() and marker.read_text() == digest:
            if stage == "select":
                m.choose(task)
                return
            rules = m.pd.read_csv(choice)
            if all(
                (directory / f"refit_{loss}_{seed}.pt").is_file()
                for loss in rules.loss
                if loss != "alternative"
                for seed in m.SEEDS
            ):
                print(task, stage, "complete")
                return
        fit_grid(task, jobs, stage, resume)
        marker.write_text(digest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["select", "refit"])
    ap.add_argument("task", nargs="+")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume a partial selection only on unchanged data and model code",
    )
    a = ap.parse_args()
    if len(a.task) > 1:
        for t in a.task:
            subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    __file__,
                    a.stage,
                    t,
                    "--jobs",
                    str(a.jobs),
                    *(["--resume"] if a.resume else []),
                ],
                check=True,
            )
    else:
        run(a.task[0], a.jobs, a.stage, a.resume)
