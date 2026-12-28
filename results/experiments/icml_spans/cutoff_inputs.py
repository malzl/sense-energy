"""Descriptive changes around the Chronos-3 cutoff and the same weekdays 52 weeks later.

Run from the root of an authorised checkout after generating the NHS training
and test arrays and full fits. Time series and model weights remain private.
"""

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT, clinical, load
from features import features

CUTOFF = pd.Timestamp("2025-01-15")
CHRONOS = np.r_[3:5, 11:39]  # medians, quantile contrasts and path summaries
assert len(CHRONOS) == 30


def readpart(part):
    start = pd.Timestamp("2024-06-01" if part == "train" else "2025-06-01")
    meta = pd.read_csv(LOCAL / "nhs" / part / "index.csv")
    meta["date"] = start + pd.to_timedelta(meta.day, unit="D")
    x = load("nhs", part, "x")
    y = load("nhs", part, "y")
    frames = []
    pos = 0
    for m, obs, old, daily, _, q in clinical(part == "train"):
        chunk = slice(pos, pos + len(m))
        np.testing.assert_array_equal(features(q, old, daily, m), x[chunk])
        np.testing.assert_array_equal(obs, y[chunk])
        np.testing.assert_array_equal(meta.iloc[chunk][["j", "day"]], m[["j", "day"]])
        lo, med, hi = [q[..., i] for i in [1, 6, 11]]
        frames.append(
            pd.DataFrame(
                dict(
                    median_mae=100 * np.abs(obs - med).mean(1),
                    width80=100 * (hi - lo).mean(1),
                    coverage80=100 * ((obs >= lo) & (obs <= hi)).mean(1),
                )
            )
        )
        pos += len(m)
    assert pos == len(meta)
    return meta, x, pd.concat(frames, ignore_index=True)


def paired(train, test, width):
    """Match days with observations in all four cells by site and day of week."""
    result = []
    for i, df in enumerate([train, test]):
        for post in (0, 1):
            delta = (df.date - CUTOFF).dt.days - 364 * i - post * width
            keep = delta.between(1 - width, 0)
            sub = pd.DataFrame(dict(j=df.j, slot=delta, week=df.week, idx=df.index)).loc[keep]
            result.append(sub.set_index(["j", "slot", "week"]).idx)
    out = pd.concat(result, axis=1, join="inner")
    assert len(out) and out.index.is_unique
    return out


def main():
    blocks = [readpart(k) for k in ("train", "test")]
    fit = torch.load(LOCAL / "nhs/nested_413_100.pt", map_location="cpu", weights_only=True)
    mu, sd = fit["mu"].numpy(), fit["sd"].numpy()
    rows = []
    for width in (14, 28, 56):
        cases = paired(blocks[0][0], blocks[1][0], width)
        j = cases.index.get_level_values("j")
        sites = j.nunique()
        wt = (1 / (pd.Series(j).map(j.value_counts()) * sites)).to_numpy()
        np.testing.assert_allclose(wt.sum(), 1)
        for i, (_meta, x, metrics) in enumerate(blocks):
            means = []
            row = dict(window=width, year=2025 + i, pairs=len(cases), sites=sites)
            for k, side in enumerate(("before", "after")):
                ix = cases.iloc[:, i * 2 + k].to_numpy()
                z = ((x[ix] - mu) / sd).clip(-6, 6)
                means.append(np.einsum("i,ijk->jk", wt, z))
                for key in metrics:
                    row[f"{key}_{side}"] = wt @ metrics[key].to_numpy()[ix]
            delta = np.abs(means[1] - means[0])
            row["forecast_shift"] = delta[CHRONOS].mean()
            row["past_shift"] = delta[39:54].mean()
            rows.append(row)
    summary = pd.DataFrame(rows)
    print(summary.round(5).to_string(index=False))
    summary.to_csv(OUT / "cutoff_inputs.csv", index=False)


if __name__ == "__main__":
    main()
