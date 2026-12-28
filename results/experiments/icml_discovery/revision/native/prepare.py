"""Reconstruct the exact public training and test contexts from the replication package."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def prepare(rep, dest, fev, neso_folder, europe_folder):
    sys.path.insert(0, str(rep))
    from reproduce_fev.europe import prepare as europe
    from reproduce_fev.forecast import fill, frame, pairs
    from reproduce_gb.forecast import array_hash, calendar

    manifest = json.loads((rep / "reproduce_fev/manifest.json").read_text())
    dest.mkdir(parents=True, mode=0o700, exist_ok=True)

    def save(task, label, contexts, targets, series, blocks):
        assert contexts.shape == (len(series), 672)
        assert np.isfinite(contexts).all() and (contexts.mean(1) > 0).all()
        assert targets.shape == (len(series), 168)
        assert array_hash(targets / contexts.mean(1, keepdims=True)) == manifest[task][label]["y"]
        print("Verified", task, label, len(series), flush=True)
        np.savez(
            dest / f"{task}_{label}_contexts.npz", context=contexts, series=series, block=blocks
        )

    for task in manifest:
        if task in ("neso", "europe"):
            continue
        y, ts, length, gap, start, first, _ = frame(task, fev)
        assert length == 7 and gap == 0
        first = start - 7 * ((start - first) // 7)
        days = np.arange(first, len(ts) - 6, 7)
        j, origins = pairs(y, days, 7)
        context_periods = origins[:, None] + np.arange(-28, 0)
        assert (context_periods.max(axis=1) == origins - 1).all()
        x = fill(y)[j[:, None], context_periods].reshape(-1, 672)
        targets = y[j[:, None], origins[:, None] + np.arange(7)].reshape(-1, 168)
        for label, ix in (("train", origins + 7 <= start), ("test", origins >= start)):
            save(task, label, x[ix], targets[ix], j[ix], (origins[ix] - start) // 14)

    for task, panels in [("neso", [calendar(neso_folder)]), ("europe", europe(europe_folder))]:
        parts = {"train": [], "test": []}
        for j, (ctx, targets) in enumerate(panels):
            np.testing.assert_array_equal(ctx[1:, -168:], targets[:-1])
            n = len(ctx)
            for label, sl in (("train", slice(28, 80)), ("test", slice(80, None))):
                parts[label].append(
                    (ctx[sl], targets[sl], np.full(n, j)[sl], (np.arange(n)[sl] - 80) // 2)
                )
        for label, part in parts.items():
            save(task, label, *[np.concatenate(v) for v in zip(*part, strict=True)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["replication", "output", "fev", "neso", "europe"]:
        p.add_argument(key, type=Path)
    args = p.parse_args()
    prepare(args.replication.resolve(), args.output, args.fev, args.neso, args.europe)
