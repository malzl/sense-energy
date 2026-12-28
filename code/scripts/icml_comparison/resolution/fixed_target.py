"""Rescore the exact same hourly target under a change in input and prediction frequency.

Do not use the highest frequency maximum as a proxy for the maximum at 60 minutes.
"""

import numpy as np
import pandas as pd
from aggregate_resolution import DEST, PUBLIC, bootstrap_weights, gain, group, interval
from paired import CADENCES, KEYS, METRICS, OUT, grid, load_data, targets
from score_resolution import crps, fpt_ppf


def independently_verify():
    # A direct pairwise evaluation checks the sorting formula and score scales.
    def score(x, y):
        e = np.abs(x - y[:, None]).mean(axis=1)
        return e - 0.5 * np.abs(x[:, :, None] - x[:, None, :]).mean(axis=(1, 2))

    n = 0
    for key in KEYS:
        d = load_data(key)
        y = d["y"].astype(float)
        tau = d["threshold"]
        yt = targets(y, tau)
        x = np.load(OUT / "pathfm" / (key + ".npy")).astype(float)
        tx = targets(x, tau).transpose(0, 2, 1)
        scale = [d["se"], d["se"], 1 / 24, 1 / 24]
        with np.load(OUT / "base" / (key + ".npz")) as f:
            direct = np.stack(
                [grid(f[k], f["lev"], 32) for k in ["peak", "ramp", "duration"]]
                + [fpt_ppf(f["prefix"], 32)],
                1,
            )
        a = pd.read_parquet(OUT / "scores" / "base" / (key + ".parquet"))
        for method, samples in [("native", direct), ("pathfm", tx)]:
            b = a[(a.method == method) & (a.members == 32)]
            np.testing.assert_array_equal(b["item"], d["ids"])
            for i, k in enumerate(METRICS):
                z = score(samples[:, i], yt[:, i]) / scale[i]
                np.testing.assert_allclose(z, b[k], rtol=0.00005, atol=0.00001)
                n += len(z)
    print("Pairwise scores checked:", n, flush=True)


def fixed(source):
    fine = min(CADENCES[source])
    key = f"{source}_{fine}m"
    p = load_data(key)
    hourly = load_data(f"{source}_60m")
    stride = 60 // fine
    s = slice(stride - 1, None, stride)
    np.testing.assert_array_equal(p["ctx"][:, s], hourly["ctx"])
    np.testing.assert_array_equal(p["y"][:, s], hourly["y"])
    x = np.load(OUT / "pathfm" / (key + ".npy")).astype(float)[:, :, s]
    y = hourly["y"].astype(float)
    tau = hourly["threshold"]
    actual = targets(y, tau)
    hourly_ensembles = targets(x, tau).transpose(0, 2, 1)
    scales = np.stack([p["se"], p["se"], np.ones(len(y)) / 24, np.ones(len(y)) / 24], axis=1)
    a = pd.read_parquet(OUT / "scores" / "base" / f"{source}_60m.parquet")
    b = a[(a.members == 32) & a.method.isin(["pathfm", "native", "native_group", "block"])].copy()
    new = b[b.method == "pathfm"].copy()
    np.testing.assert_array_equal(new["item"], p["ids"])
    new["method"] = "fine_pathfm"
    new[METRICS] = crps(hourly_ensembles, actual) / scales
    new["step"] = crps(x.transpose(0, 2, 1), y).mean(axis=1) / p["se"]
    return group(pd.concat([b, new], ignore_index=True))


def main():
    independently_verify()
    z = pd.concat([fixed(s) for s in CADENCES], ignore_index=True)
    z.to_csv(DEST / "hourly.csv", index=False)
    w, f = bootstrap_weights()
    rows = []
    for metric in METRICS + ["step"]:
        mat = z.pivot(index="source", columns="method", values=metric)
        for name, ref in [
            ("fine_pathfm", "pathfm"),
            ("native", "fine_pathfm"),
            ("native_group", "fine_pathfm"),
            ("block", "fine_pathfm"),
        ]:
            if mat[name].isna().any():
                continue
            r = np.log(mat[name] / mat[ref])
            v = r.loc[PUBLIC].to_numpy()
            ci = interval(gain(w @ v), f)
            rows.append(
                dict(
                    metric=metric,
                    method=name,
                    ref=ref,
                    gain=gain(v.mean()),
                    lo=ci[0],
                    hi=ci[1],
                    wins=(v < 0).sum(),
                    sense=gain(r["sense"]),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "hourly_ratios.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
