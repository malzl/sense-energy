"""Verify Ontario and Brazil context arrays and raw forecast paths without outcomes."""

import argparse
import csv
from pathlib import Path

import numpy as np
from fingerprints import record


def check(work):
    count = 0
    with Path(__file__).with_name("fingerprints.csv").open() as f:
        for row in csv.DictReader(f):
            if row["task"] not in ("ontario", "brazil"):
                continue
            key = row["task"] + "_" + row["part"]
            with np.load(work / f"{key}_contexts.npz") as a:
                raw = a["context"].astype("<f8")
            v = np.load(work / f"{key}_pathfm.npy", mmap_mode="r")
            assert raw.shape == (int(row["n"]), 672)
            assert v.dtype == "<f4" and v.shape == (len(raw), 112, 168)
            assert np.isfinite(v).all()
            assert record(raw) == row["context_float64_sha256"]
            assert record(raw.astype("<f4")) == row["context_float32_sha256"]
            identical = record(v) == row["forecast_float32_sha256"]
            print(
                key,
                len(v),
                "exact contexts,",
                "exact paths" if identical else "path digest differs from A100 reference",
            )
            count += 1
    assert count == 4


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the arrays")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    check(p.parse_args().work)
