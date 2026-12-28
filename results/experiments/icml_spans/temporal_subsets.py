"""Refit the original fixed-design subset controls on eligible labels only.

The main validation-selected models are fitted in temporal_run.py. Here we
keep the optimisation schedule and mixing weight constant across subset sizes.
The subsets are nested within each task. All test cases and all historical
features are unchanged. Run from a fresh process, with SPANS_SLOTS=48.
"""

import argparse
import itertools
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

import data
import fit
import numpy as np
import pandas as pd
import sample_efficiency as study
import sample_efficiency_updates as updates
import score
import torch
from temporal_selection import fit_indices


def use_arrays(root):
    for module in (data, fit, score, study, updates):
        module.LOCAL = Path(root)


def estimate(job):
    task, kind, seed, fraction = job
    fit.fit(task, kind, seed, fraction)


def run(task, jobs):
    # Training labels are copied to an isolated directory. The test data and
    # history summaries are linked read only for scoring after all fits.
    src = data.ROOT / "local" / task
    m = pd.read_csv(src / "train/index.csv")
    ix = fit_indices(task, m)
    with TemporaryDirectory(dir=src) as tmp:
        dst = Path(tmp) / task
        (dst / "train").mkdir(parents=True)
        for k in ("x", "label"):
            x = np.load(src / "train" / (k + ".npy"), mmap_mode="r")
            np.save(dst / "train" / (k + ".npy"), x[ix])
        m.iloc[ix].to_csv(dst / "train/index.csv", index=False)
        grid = list(itertools.product([task], study.MODELS, score.SEEDS, [100, 30, 10]))
        with mp.get_context("spawn").Pool(jobs, initializer=use_arrays, initargs=(tmp,)) as pool:
            list(pool.imap_unordered(estimate, grid, chunksize=1))
        for name in ("test", "ranks.npz", "other.npz"):
            assert (src / name).exists()
            (dst / name).symlink_to(src / name)
        use_arrays(tmp)
        try:
            study.run(task)
            if task == "redset":
                updates.main()
        finally:
            use_arrays(src.parent)
        print(task, "complete", len(ix), "available labels", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", nargs="+", choices=study.DOMAINS)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for name in args.task:
        run(name, args.jobs)
