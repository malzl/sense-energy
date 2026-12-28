"""Rebuild past-only hourly inputs in the row order of existing weekly archives.

The licensed clinical archives and all case-level outputs must stay private.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def write(out, task, split, j, day, b, x, raw_y, verified):
    observed = raw_y[j[:, None], day[:, None] + np.arange(7)].reshape(-1, 168)
    context = x[j[:, None], day[:, None] + np.arange(-28, 0)].reshape(-1, 672)
    assert np.isfinite(context).all() and (context.mean(1) > 0).all()
    assert pd.MultiIndex.from_arrays([j, day]).is_unique and day.min() >= 28
    np.testing.assert_array_equal(observed / context.mean(1, keepdims=True), verified)
    np.savez(out / f"{task}_{split}_contexts.npz", context=context, series=j, block=b)
    print(task, split, len(j), "validated full response array", flush=True)


def clinical(cache, panel, out):
    with np.load(panel, allow_pickle=False) as data:

        def hours(k):
            return data[k].astype(float).reshape(-1, 24, 2, 77).sum(2).transpose(2, 0, 1)

        x, y = hours("hist"), hours("y")
    for split in ("test", "train"):
        stem = f"chronos_sites_{split}"
        meta = pd.read_csv(cache / f"{stem}_meta.csv")
        with np.load(cache / f"{stem}_x.npz") as data:
            write(
                out, "sites", split, meta.j.values, meta.day.values, meta.b.values, x, y, data["y"]
            )


def portugal(cache, public, archive, source_dir, out):
    sys.path.insert(0, str(source_dir))
    from extra_portugal import source

    for group in ("original", "additional"):
        if group == "original":
            with np.load(public / "electricity.npz") as data:
                values = data["y"]
        else:
            _, values, _ = source(archive)
        y = values.reshape(len(values), values.shape[1], 24, 2).mean(-1).transpose(1, 0, 2).copy()
        x = y.copy()
        excluded = ~np.isfinite(x[0]).all(1)
        for i in np.flatnonzero(excluded):
            assert i > 0 and np.isfinite(x[:, i - 1]).all()
            x[:, i] = x[:, i - 1, -1, None]
        for part in ("test", "fit") if group == "original" else ("test",):
            split = "train" if part == "fit" else "test"
            with np.load(cache / f"{group}_{part}.npz") as data:
                write(
                    out,
                    "portugal_" + group,
                    split,
                    data["j"],
                    data["day"],
                    data["b"],
                    x,
                    y,
                    data["y"],
                )


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__)
    ps.add_argument("out", type=Path)
    ps.add_argument("--clinical", type=Path, nargs=2, metavar=("CACHE", "PANEL"))
    ps.add_argument(
        "--portugal", type=Path, nargs=4, metavar=("CACHE", "PUBLIC", "ARCHIVE", "SOURCE_DIR")
    )
    args = ps.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.clinical:
        clinical(*args.clinical, args.out)
    if args.portugal:
        portugal(*args.portugal, args.out)
