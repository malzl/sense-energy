"""Additional development check. Change the forecast origin before revealing the new data."""

import argparse
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from exposure import OUT, boot, network, samples
from origins import ARMS, score, train


def three_scores(net, case, scale, origins):
    observed = score(net, case, scale, [0, 15])
    hidden = case.clone()
    hidden[:, 336:351] = torch.nan
    delayed = score(net, hidden, scale, [0, 15])
    np.testing.assert_array_equal(observed[:, 0], delayed[:, 0])
    return np.stack((observed[:, 0], delayed[:, 1], observed[:, 1]), axis=1)


def report(day, series, group, scores, dose):
    # Columns are early, midnight with delayed readings, midnight with readings.
    crps = scores[..., 0]
    revision = crps[..., [0, 1, 0]] - crps[..., [1, 2, 2]]
    values = np.concatenate([crps, revision], axis=-1)
    if dose:
        signs = np.array([1.0, -1.0, -1.0, 1.0])
        values = np.concatenate([values, (values * signs[None, :, None]).sum(1, keepdims=True)], 1)
    site, b = boot(values.reshape(len(day), -1), day, series, group, draws=2000, block=28)
    mean = site.mean(0).reshape(-1, 6)
    lo, hi = np.percentile(b.reshape(-1, len(mean), 6), [2.5, 97.5], axis=0)
    np.testing.assert_allclose(mean[:, 3:5].sum(1), mean[:, 5], atol=1e-10)
    rows = []
    for k, label in enumerate([*ARMS, "interaction"] if dose else ["frozen"]):
        row = dict(dose=dose, arm=label)
        for i, stage in enumerate(["early", "masked", "late", "timing", "reveal", "total"]):
            row.update({stage: mean[k, i], stage + "_low": lo[k, i], stage + "_high": hi[k, i]})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=["sense", "uci"])
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()
    day, j, g, x, scale = samples(args.source)
    net = network(args.threads)
    doses = (1, 4, 16)
    # Use the original procedure, with a second inference call on each checkpoint.
    with patch("origins.score", three_scores):
        initial, fitted = train(net, x, scale, args.seed, args.lr, doses, (0, 1, 15))
    result = pd.concat(
        [report(day, j, g, initial[:, None], 0)]
        + [report(day, j, g, z, d) for d, z in zip(doses, fitted, strict=True)]
    )
    tag = f"{args.source}_{args.seed}_{args.lr}"
    result.to_csv(OUT / f"withheld_{tag}.csv", index=False)
    print(result.loc[result.arm == "interaction", ["dose", "timing", "reveal", "total"]])


if __name__ == "__main__":
    main()
