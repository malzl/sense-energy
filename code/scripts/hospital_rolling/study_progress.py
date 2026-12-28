"""Public counts for the live forecasting study. No identifiers or readings."""

import argparse
import os
import time

import numpy as np
import pandas as pd
from cadence_scores import CACHE, FULL_CACHE, FULL_OUT, FULL_SITE, OUT, SITE, panel, window_labels
from cpu_residuals import ARMS, DIRECTORY
from dispatch import COV, DAILY, SPECS
from grid import DEST, PRIV
from stream import RAM


def count_files(base, anchors, offsets, archived=False):
    n = 0
    for b in anchors:
        directory = base / str(b)
        if not directory.is_dir():
            continue
        names = set(os.listdir(directory))
        n += sum(
            f"{d:02d}.npz" in names or (archived and f"{d:02d}.verified" in names) for d in offsets
        )
    return n


def rows():
    for full in (False, True):
        for hours in (6,) if full else (24, 12, 6):
            for kind, keys in (("Chronos", DAILY), ("CPU", [] if full else ARMS)):
                for key in keys:
                    cpu = kind == "CPU"
                    visit = key in COV
                    method = "cpu_" + key if cpu else key
                    a = panel(visit, full)
                    anchors = a["anchors"]
                    offsets = range(0, 48, 2 * hours)
                    n = len(anchors) * len(offsets)
                    base = f"{method}_{60 * hours}"
                    site = (FULL_SITE if full else SITE) / (base + ".npz")
                    report = (FULL_OUT if full else OUT) / (base + ".csv")
                    labels = window_labels(a, hours * 60, full)
                    ready = False
                    if site.exists() and report.exists():
                        with np.load(site) as f:
                            ready = all(np.array_equal(f[k], v) for k, v in labels.items())
                            if not ready:
                                raise RuntimeError(f"Stale {report}")
                            np.testing.assert_array_equal(f["scale"], a["scale"])
                            np.testing.assert_array_equal(f["anchors"], anchors)
                            assert len(f["lead_h"]) == 336
                    scored = (
                        n
                        if ready
                        else count_files((FULL_CACHE if full else CACHE) / method, anchors, offsets)
                    )
                    generated = (
                        scored
                        if cpu
                        else count_files(RAM / "native" / method, anchors, offsets, True)
                    )
                    if cpu:
                        saved = sum(
                            len(anchors) * n_new
                            for stride, name, n_new in [
                                (24, "daily", 1),
                                (12, "12h", 1),
                                (6, "6h", 2),
                            ]
                            if stride >= hours and (DIRECTORY / key / (name + ".npz")).is_file()
                        )
                    else:
                        saved = count_files(PRIV / "output_receipts" / method, anchors, offsets)
                    yield dict(
                        period=labels["period"],
                        cohort="visits" if visit else "main",
                        hours=hours,
                        method=method,
                        levels=103 if cpu or SPECS[key][0] != "chronos2" else 21,
                        dates=len(anchors),
                        issues=n,
                        computed=generated,
                        scored=scored,
                        archived=saved,
                        report_ready=ready,
                        **{k: v for k, v in labels.items() if k != "period"},
                    )


def write(frame, name):
    path = DEST / name
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if not RAM.is_dir():
        raise RuntimeError("Run on host")
    while True:
        t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        df = pd.DataFrame(rows())
        df["checked_utc"] = t
        write(df, "fresh_progress.csv")
        stats = df.groupby(["period", "cohort", "hours"], as_index=False).agg(
            configurations=("method", "size"),
            completed_reports=("report_ready", "sum"),
            required_issues=("issues", "sum"),
            computed=("computed", "sum"),
            scored=("scored", "sum"),
            archived=("archived", "sum"),
        )
        stats["checked_utc"] = t
        write(stats, "fresh_summary.csv")
        print(stats.to_string(index=False), flush=True)
        if not args.watch or (df.report_ready.all() and df.archived.eq(df.issues).all()):
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
