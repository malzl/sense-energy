"""Hold paths and marginal forecasts fixed. Only the measurement grid varies."""

import sys

import numpy as np
import pandas as pd
from paired import CADENCES, OUT, PILOT, grid, load_data, wait_file

sys.path.insert(0, str(PILOT))
from baselines import _ranked  # noqa: E402
from score_resolution import crps  # noqa: E402


def measure(x, y, se):
    actual = np.max(np.abs(np.diff(y, axis=1)), axis=1)
    peak = np.max(np.abs(np.diff(x, axis=2)), axis=2)
    return crps(peak, actual) / se, crps(x.swapaxes(1, 2), y).mean(axis=1) / se


def run(source):
    fine = min(CADENCES[source])
    key = f"{source}_{fine}m"
    data = load_data(key)
    y = data["y"].astype(float)
    ref = np.load(wait_file(OUT / "pathfm" / (key + ".npy"))).astype(float)
    with np.load(wait_file(OUT / "base" / (key + ".npz"))) as f:
        q, lev = f["q"], f["lev"]
    se = data["se"]
    result = []
    for n in [8, 16, 32]:
        raw = ref[:, :n]
        joint = _ranked(grid(q, lev, n), raw)
        # Another forecast, same rank order, values from the original ensemble only.
        values = np.quantile(ref, (np.arange(n) + 0.5) / n, axis=1, method="averaged_inverted_cdf")
        own = _ranked(values.transpose(1, 2, 0), raw)
        for minutes in CADENCES[source]:
            stride = minutes // fine
            s = slice(stride - 1, None, stride)
            np.testing.assert_array_equal(y[:, s], load_data(f"{source}_{minutes}m")["y"])
            for name, paths in [("raw", raw), ("own", own), ("matched", joint)]:
                ramp, step = measure(paths[:, :, s], y[:, s], se)
                row = pd.DataFrame(
                    dict(ramp=ramp, step=step, window=data["window"], dim=data["dim"])
                )
                if source == "sense":
                    score = row[["ramp", "step"]].mean()
                else:
                    score = row.groupby(["window", "dim"]).mean().groupby(level=0).mean().mean()
                result.append(dict(source=source, m=n, minutes=minutes, method=name, **score))
    return pd.DataFrame(result)


if __name__ == "__main__":
    d = pd.concat([run(source) for source in CADENCES])
    root = OUT / "summary"
    root.mkdir(exist_ok=True, parents=True)
    d.to_csv(root / "fixed_paths.csv", index=False)
    for m in (8, 16, 32):
        a = d[d.m == m].pivot(index=["source", "minutes"], columns="method", values="ramp")
        print(m, (100 * (a.div(a.raw, axis=0) - 1)).round(2).to_string())
