"""Add 12-hourly, then six-hourly fresh CPU origins from private daily factors.

Call after cpu_residuals.py or with --wait while that job runs. Each stage adds
only new 16:30-relative offsets. Completed forecast origins are never scored
twice. --restore-cache recreates missing volatile verification entries, checking
the exact archived errors before accepting every entry.
"""

import argparse
import multiprocessing as mp
import os
import shutil
import time

import numpy as np
from cadence_scores import path_for, score_fresh, write_issue
from cpu_residuals import ARMS, DIRECTORY, Replay, audit_crps, error, store
from grid import P
from stream import RAM

STAGES = {1440: ("daily", [0]), 720: ("12h", [24]), 360: ("6h", [12, 36])}


def archive(arm, minutes):
    return DIRECTORY / arm / (STAGES[minutes][0] + ".npz")


def ready(arms, wait):
    missing = [k for k in arms if not archive(k, 1440).is_file()]
    while missing:
        if not wait:
            raise RuntimeError(f"Run cpu_residuals.py first for {missing}")
        print("Awaiting daily archives", len(missing), missing[:3], flush=True)
        time.sleep(30)
        missing = [k for k in missing if not archive(k, 1440).is_file()]


def advance(arm, minutes, smoke=False, restore=False):
    tic = time.monotonic()
    key = "cpu_" + arm
    path = archive(arm, minutes)
    if path.is_file() and not (smoke or restore):
        print(arm, minutes, "already archived", flush=True)
        return
    if not path.is_file() and minutes == 1440:
        raise RuntimeError(f"Complete the daily study for {arm} first")
    fit = Replay(arm)
    a = fit.a
    with np.load(archive(arm, 1440)) as base:
        np.testing.assert_array_equal(base["split"], a["split"])
        np.testing.assert_array_equal(base["anchors"], a["anchors"])
    bs = a["anchors"]
    offsets = np.array(STAGES[minutes][1])
    if smoke:
        cut = np.flatnonzero(np.diff(bs) > 48)
        ix = np.unique(np.r_[0, cut, cut + 1, len(bs) - 1])
        bs = bs[ix]
    shape = (len(bs), len(offsets), len(a["scale"]), 336)
    archived = path.is_file() and not smoke
    if archived:
        with np.load(path) as f:
            np.testing.assert_array_equal(f["split"], a["split"])
            np.testing.assert_array_equal(bs, f["anchors"])
            np.testing.assert_array_equal(offsets, f["offsets"])
            errors = f["error"]
            assert errors.shape == shape
    else:
        errors = np.empty(shape, dtype="f")
    for i, b in enumerate(bs):
        if i % 16 == 0 and not smoke and shutil.disk_usage(RAM).free < 15 * 2**30:
            raise OSError("Shared memory reserve")
        selected = []
        for j, u in enumerate(offsets):
            src = path_for(key, b, u)
            if smoke or not src.is_file():
                selected.append(j)
            else:
                with np.load(src) as f:
                    if "split" not in f or not np.array_equal(f["split"], a["split"]):
                        selected.append(j)
                    else:
                        assert int(f["origin"]) == b + u
                        if not archived:
                            errors[i, j] = f["residual"]
        if not selected:
            continue
        q = fit.forecast(b, offsets[selected])
        if smoke:
            batch = fit.forecast(b, [0, 12, 24, 36])
            np.testing.assert_array_equal(q, batch[offsets[selected] // 12])
        for h, j in enumerate(selected):
            u = offsets[j]
            data = score_fresh(a, b + u, q[h], P)
            audit_crps(a, b + u, q[h], data)
            np.testing.assert_array_equal(data["residual"], error(a, b, q[h], u))
            if archived:
                np.testing.assert_array_equal(data["residual"], errors[i, j])
            else:
                errors[i, j] = data["residual"]
            if not smoke:
                write_issue(key, b, u, data)
        if i % 48 == 0:
            print(arm, minutes, i + 1, len(bs), round(time.monotonic() - tic, 1), flush=True)
    if not (smoke or archived):
        origins = bs[:, None] + offsets
        store(
            path,
            split=a["split"],
            anchors=bs,
            offsets=offsets,
            scale=a["scale"],
            wall_ns=a["wall"][origins],
            utc_ns=a["utc"][origins],
            error=errors,
        )
        with np.load(path) as f:
            np.testing.assert_array_equal(f["error"], errors)
    print(
        arm,
        minutes,
        "verified",
        len(bs),
        "dates",
        len(offsets),
        "offsets",
        int(np.isfinite(errors).sum()),
        "errors",
        round(time.monotonic() - tic, 1),
        "seconds",
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--restore-cache", action="store_true")
    parser.add_argument("--through", type=int, choices=STAGES, default=360)
    args = parser.parse_args()
    if not args.smoke and (not RAM.is_dir() or RAM.stat().st_mode & 0o077):
        raise RuntimeError("Run on host with existing private rolling cache")
    ready(args.only, args.wait)
    for minutes in STAGES:
        if minutes < args.through or (minutes == 1440 and not args.restore_cache):
            continue
        print("CPU cadence", minutes, "minutes", flush=True)
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            pool.starmap(
                advance,
                [(k, minutes, args.smoke, args.restore_cache) for k in args.only],
                chunksize=1,
            )
