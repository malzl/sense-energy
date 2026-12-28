"""Aggregate completed IFS-four test arms. Do not rank incomplete days."""

import os, sys, time
import numpy as np
import pandas as pd
from ifs4_native import WX4, OUTPUT, KEYS, VISITS, REFRESH_HOURS
from ifs4_trees import ARMS
from ensemble_score import panel
from cadence_scores import fields, atomic
from summarise import confidence, publish
from ensemble_source import ROLL

DEST = ROLL / "ensemble" / "ifs4"
ACTIVE = OUTPUT / "mean"
MODELS = (
    KEYS
    + ["timexer_" + k for k in ("history", "calendar", "temperature", "solar")]
    + ["cpu_" + k for k in ARMS]
)
OFFSETS = [0, 24, 12, 36]


def paths(key, off, anchors):
    folder = ACTIVE / key / str(off)
    return [folder / str(b) / "scores.npz" for b in anchors]


def summary(key, a, mins, smoke=False):
    anchors = a["anchors"][:3] if smoke else a["anchors"]
    offs = OFFSETS[: 1440 // mins]
    n = len(a["scale"])
    blocks = (anchors - anchors[0]) // (14 * 48)
    shape = (int(blocks.max()) + 1, n, 8, 9)
    total = np.zeros(shape, "d")
    for off in offs:
        root = WX4 / "blocks" / key / (str(off) + ".npz")
        if root.exists() and not smoke:
            with np.load(root) as z:
                np.testing.assert_array_equal(z["split"], a["split"])
                total += z["values"]
            continue
        vals = np.zeros_like(total)
        for group, b, path in zip(blocks, anchors, paths(key, off, anchors)):
            with np.load(path) as f:
                assert f["origin"] == b + off
                np.testing.assert_array_equal(f["split"], a["split"])
                crps = f["crps"]
                block = fields(crps, f["residual"], f["width80"], f["covered"])
                vals[group, :, :7, :8] += block.reshape(n, 7, 48, -1).sum(axis=2, dtype="d")
                if "original_crps" in f:
                    diff = crps - f["original_crps"]
                    vals[group, :, :7, 8] += np.nansum(diff.reshape(n, 7, 48), axis=2, dtype="d")
                else:
                    vals[group, :, :7, 8] = np.nan
        vals[:, :, 7] = vals[:, :, :7].sum(2)
        if not smoke:
            atomic(root, values=vals, split=a["split"])
        total += vals
    ids = anchors[0] + 14 * 48 * np.arange(len(total))
    combined = total.sum(0)
    count = combined[:, :, :1]
    result = np.divide(
        combined[:, :, 1:], count, out=np.full_like(combined[:, :, 1:], np.nan), where=count > 0
    )
    frame = pd.DataFrame(
        dict(
            lead=["day_" + str(i) for i in range(1, 8)] + ["week"],
            cases=count[:, :, 0].sum(0).astype(int),
            sites=(count[:, :, 0] > 0).sum(0),
        )
    )
    frame["model"] = key
    frame["refresh_hours"] = mins // 60
    frame["issues"] = len(anchors) * len(offs)
    for i, k in enumerate(
        ["crps", "mae", "bias", "coverage50", "coverage80", "coverage90", "width80", "delta_crps"]
    ):
        values = result[:, :, i]
        if not np.isfinite(values).any():
            continue
        frame[k + "_pct"] = 100 * np.nanmean(values, axis=0)
        if k in ("crps", "mae", "delta_crps"):
            ci = confidence(ids, total[:, :, None, :][:, :, :, :, [0, i + 1]])[:, 0]
            frame[k + "_lo95"] = ci[0] * 100
            frame[k + "_hi95"] = ci[1] * 100
            frame[k + "_kW"] = np.nanmean(values * a["scale"][:, None] * 2, axis=0)
    return frame


def report():
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    jobs = []
    for key in MODELS:
        a = panel(key.removeprefix("cpu_") in VISITS)
        bs = a["anchors"]
        counts = []
        for off in OFFSETS:
            folder = ACTIVE / key / str(off)
            counts.append(
                sum((folder / str(b) / "scores.npz").exists() for b in bs) if folder.is_dir() else 0
            )
        for i, mins in [(1, 1440), (2, 720), (4, 360)]:
            done = sum(counts[:i])
            state = (
                "complete"
                if done == i * len(bs)
                else "in progress"
                if sum(counts[i // 2 : i])
                else "pending"
            )
            active = mins >= REFRESH_HOURS * 60
            if not active:
                state = "saved" if done == i * len(bs) else "deferred"
            dest = DEST / (key + "_" + str(mins) + ".csv")
            records.append(
                dict(
                    model=key,
                    refresh_hours=mins // 60,
                    state=state,
                    scored=done,
                    required=len(bs) * i,
                    distinct_new_slot_scores=sum(counts[i // 2 : i]),
                )
            )
            if state == "complete" and not dest.exists():
                jobs.append((key, a, mins, dest))
    table = pd.DataFrame(records)
    publish(table[table.refresh_hours >= REFRESH_HOURS], DEST / "progress.csv")
    publish(table[table.refresh_hours < REFRESH_HOURS], DEST / "deferred.csv")
    for k, a, mins, dest in jobs:
        print("publish", k, mins, flush=True)
        publish(summary(k, a, mins), dest)
    return (table.loc[table.refresh_hours >= REFRESH_HOURS, "state"] == "complete").all()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "check":
        print(summary("temperature", panel(False), 1440, True).iloc[-1, :5])
    elif sys.argv[1] == "once":
        report()
    else:
        end = int(sys.argv[1]) + 450
        while time.time() < end:
            if report():
                sys.exit(0)
            time.sleep(120)
        report()
