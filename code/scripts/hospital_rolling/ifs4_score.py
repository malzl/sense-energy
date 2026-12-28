"""Score original test issues and retain native distributions locally. No network operations."""

import time, os, sys
import numpy as np
from ifs4_native import TEMP, OUTPUT, VISITS, SPECS
from ensemble_score import panel, store
from cadence_scores import schema


def drain():
    n = 0
    for path in sorted(TEMP.glob("*/*/*/*.npz")):
        if ".part." in path.name:
            continue
        style, key, d, _ = path.relative_to(TEMP).parts
        b = int(path.stem)
        off = int(d)
        folder = OUTPUT / style / key / d / path.stem
        folder.mkdir(exist_ok=True, parents=True)
        a = panel(key in VISITS)
        if not (folder / "scores.npz").exists():
            with np.load(path) as z:
                assert int(z["origin"]) == b + off
                np.testing.assert_array_equal(z["split"], a["split"])
                np.testing.assert_array_equal(z["p"], schema(SPECS[key][0])[1])
                store(folder, key, a, b, off, z["q"], z["p"], z["daily"] if "daily" in z else None)
        assert (folder / "distribution.npz").exists()
        # The local distribution was round-trip checked by store.
        path.unlink()
        n += 1
    return n


if __name__ == "__main__":
    os.umask(0o077)
    until = int(sys.argv[1])
    while time.time() < until + 300:
        if not drain():
            time.sleep(10)
    drain()
