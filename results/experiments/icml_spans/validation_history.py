"""Reconstruct the archived historical forecasts for validation within each training sample.

Run from the study root. Give the panel names as arguments. The public panels
require prepared input files. The NHS panel requires the restricted source data.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASKS = (
    "nhs",
    "electricity",
    "redset",
    "fev_entsoe_15T",
    "fev_redset_15T",
    "fev_redset_1H",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
)


def source(domain):
    if domain == "nhs":
        from data import clinical

        return clinical(True)
    if domain.startswith("fev_"):
        import fev_peaks

        return fev_peaks.panel(*fev_peaks.read(domain.removeprefix("fev_")), train=True)
    import public

    return public.panel(domain, early=True)


def collect(domain):
    if domain not in TASKS:
        raise ValueError(f"Unknown training panel {domain}")
    folder = HERE / "local" / domain / "train"
    y = np.load(folder / "y.npy", mmap_mode="r")
    x = np.load(folder / "x.npy", mmap_mode="r")
    index = pd.read_csv(folder / "index.csv")
    n, slots = y.shape
    assert x.shape == (n, 54, slots) and len(index) == n
    os.environ["SPANS_SLOTS"] = str(slots)
    from features import features

    groups = {"daily": [], "alt": []}
    pos = 0
    for m, obs, old, daily, alt, q in source(domain):
        end = pos + len(m)
        pd.testing.assert_frame_equal(
            m.reset_index(drop=True),
            index.iloc[pos:end].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
        np.testing.assert_array_equal(y[pos:end], obs)
        np.testing.assert_array_equal(x[pos:end], features(q, old, daily, m))
        for key, paths in (("daily", daily), ("alt", alt)):
            assert paths.shape == (len(m), 28, slots)
            assert np.isfinite(paths).all() and (paths >= 0).all()
            groups[key].append(paths)
        pos = end
    assert pos == n
    for key, parts in groups.items():
        out = folder / (key + ".npy")
        trajectories = np.concatenate(parts)
        assert trajectories.shape == (n, 28, slots)
        if not out.exists():
            with out.open("xb") as file:
                np.save(file, trajectories, allow_pickle=False)
        np.testing.assert_array_equal(np.load(out, mmap_mode="r"), trajectories)
    print(f"{domain}: verified {n} training profiles, 28 paths each, {slots} steps", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or TASKS[1:]
    if len(names) == 1:
        collect(names[0])
    else:
        for name in names:
            subprocess.run([sys.executable, "-Bu", __file__, name], check=True)
