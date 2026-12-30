"""Load signed median errors (median minus truth, site-normalised) of the rolling benchmark.
E[date, offset(0,12,24,36), site, lead(0..335)]; target row = anchor + offset + lead."""

import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "results/experiments/clinical_review/profiles/rolling/private"
# Site-level errors are private: the cache stays outside the repository.
CACHE = Path(os.environ.get("REVISION_CACHE", f"/tmp/sense-revision-pilot-{os.getuid()}"))
CACHE.mkdir(mode=0o700, exist_ok=True)
OFF = (0, 12, 24, 36)
with np.load(ROOT / "cadence_scores" / "large_360.npz") as f:
    ANCHORS = f["anchors"].copy()
    SCALE = f["scale"].copy()  # noqa: E702


def frozen(key):
    out = CACHE / f"{key}.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    E = np.full((len(ANCHORS), 4, 77, 336), np.nan, "f4")
    miss = 0  # noqa: E702
    for i, b in enumerate(ANCHORS):
        for j, d in enumerate(OFF):
            p = ROOT / "output_receipts" / key / str(b) / f"{d:02d}.npz"
            if not p.exists():
                miss += 1
                continue  # noqa: E702
            with np.load(p) as f:
                E[i, j] = f["error_test"] if "error_test" in f.files else f["error_full"]
    np.save(out, E)
    print(key, "missing files", miss, flush=True)  # noqa: E702
    return E


def cpu(arm):
    out = CACHE / f"cpu_{arm}.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    E = np.full((len(ANCHORS), 4, 77, 336), np.nan, "f4")
    for name, js in (("daily", [0]), ("12h", [2]), ("6h", [1, 3])):
        with np.load(ROOT / "cpu_residuals" / arm / f"{name}.npz") as f:
            assert np.array_equal(f["anchors"], ANCHORS)
            assert list(f["offsets"]) == [OFF[j] for j in js], (name, f["offsets"])
            e = f["error"]
            for k, j in enumerate(js):
                E[:, j] = e[:, k]
    np.save(out, E)
    return E


def get(key):
    return cpu(key[4:]) if key.startswith("cpu_") else frozen(key)


if __name__ == "__main__":
    import sys

    t = time.time()
    for k in sys.argv[1:]:
        E = get(k)
        print(
            k,
            E.shape,
            "finite share",
            float(np.isfinite(E).mean()),
            "rmse",
            float(np.sqrt(np.nanmean(np.square(E)))),
            f"{time.time() - t:.0f}s",
            flush=True,
        )  # noqa: E702
