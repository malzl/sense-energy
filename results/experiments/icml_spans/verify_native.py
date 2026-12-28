"""Rebuild feature matrices and compare forecast decisions with literal changes to each profile."""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
from fev_peaks import MANIFEST, panel, read
from shenzhen import check


def verify(name):
    from data import LOCAL, load
    from features import features
    from peak_spans import STEP, T, recover, soft_targets
    from score import K

    if name == "source":
        inputs = check()
        domain = "shenzhen_source"
    else:
        inputs = read(name)
        domain = "fev_" + name
    for train in [True, False]:
        part = "train" if train else "test"
        x = load(domain, part, "x")
        y = load(domain, part, "y")
        labels = load(domain, part, "label")
        meta = pd.read_csv(LOCAL / domain / part / "index.csv")
        first = 0
        for m, obs, old, daily, alt, q in panel(*inputs, train):
            end = first + len(m)
            ix = slice(first, end)
            np.testing.assert_array_equal(m.to_numpy(), meta.iloc[ix].to_numpy())
            np.testing.assert_array_equal(x[ix], features(q, old, daily, m))
            np.testing.assert_array_equal(y[ix], obs)
            np.testing.assert_array_equal(labels[ix], soft_targets(obs))
            if not train:
                for key, v in [("daily", daily), ("alt", alt)]:
                    np.testing.assert_array_equal(load(domain, part, key)[ix], v)
            first = end
        assert first == len(y)
        print(name, part, first, "reconstructed", flush=True)

    # Evaluate all 2, 4 and 6 hour starts at 5%, 10% and 20%.
    count = 0
    maximum = y.max(1)
    for k in K:
        forecast = recover(labels, k)
        for b in [1, 2, 4]:
            d = b * STEP
            for i in range(T - k + 1):
                mask = (np.arange(T) >= i) & (np.arange(T) < i + k)
                achieved = maximum - np.maximum(y - d * mask, 0).max(1)
                np.testing.assert_allclose(achieved / d, forecast[:, b - 1, i], atol=2e-6, rtol=0.0)
                count += len(y)
    print(name, count, "explicit reductions verified", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name in [*MANIFEST["tasks"], "source"]:
            subprocess.run([sys.executable, "-Bu", __file__, name], check=True)
    else:
        name = sys.argv[1]
        task = "SZ_TAXI_15T" if name == "source" else name
        os.environ["SPANS_SLOTS"] = str(MANIFEST["tasks"][task]["config"]["horizon"])
        verify(name)
