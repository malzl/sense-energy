"""Daily LightGBM check for Fig. 6, adding the eligible extra inputs together.

Run locally on the scoring host before paper_inputs.py. Leaves the main queue
unchanged. Retains the private model, 103-level calibration and signed errors.
"""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
from cadence_scores import run_pass
from cpu_continue import advance
from cpu_residuals import daily, inputs
from features import design
from grid import PRIV


def check_design():
    a = inputs("joint")
    # Match the three one-source fits at the ends of the record, at both
    # clock changes and during the KH03 revision window.
    u = np.repeat(a["anchors"], 77)
    j = np.tile(np.arange(77), len(a["anchors"]))
    for h in [0, 47, 335]:
        t = np.minimum(u + h, a["split"][-1] - 1)
        expected = design(a, u, j, t, "control")
        for arm in ("beds", "air", "pollen"):
            expected.update(design(a, u, j, t, arm))
        joint = design(a, u, j, t, "joint")
        assert expected.keys() == joint.keys() and "vehicles" not in joint
        assert {"holiday", "temperature", "grass", "pm25", "occupied_fraction"} <= joint.keys()
        for k in joint:
            np.testing.assert_array_equal(joint[k], expected[k])
    print("Combined inputs checked against each separate model.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    check_design()
    if args.smoke:
        with tempfile.TemporaryDirectory(dir=PRIV) as folder:
            daily("joint", Path(folder), smoke=True)
    else:
        daily("joint")
        advance("joint", 1440, restore=True)
        if not run_pass(["cpu_joint"], [1440]):
            raise RuntimeError("Incomplete joint score records")
