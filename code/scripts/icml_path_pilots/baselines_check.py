"""Verify saved arrays independently and print aggregate diagnostics only."""

import argparse

import numpy as np
from panel import RESULT, sources


def expected(values, levels):
    p = (np.arange(32) + 0.5) / 32
    j = np.interp(p, levels, np.arange(len(levels)))
    lo, hi = np.floor(j).astype(int), np.ceil(j).astype(int)
    z = np.sort(values.astype(float), axis=-1)
    return (z[..., lo] + (j - lo) * (z[..., hi] - z[..., lo])).swapaxes(1, 2).astype(np.float32)


def check(model, source):
    full = source == "sense_full"
    with np.load(RESULT / model / f"{source}.npz") as f:
        counts = len(f["ids"])
        q = f["q"]
        levels = f["levels"]
        assert q.shape[0] == counts
    target = expected(q, levels)
    del q
    names = {"baron", "asktwice", "baron_rank", "asktwice_rank"}
    if model == "base":
        names.add("daily_extrema")
    if full:
        names.add("implied_ar")

    def validate(arr, sorted_match):
        assert arr.shape == target.shape and arr.dtype == np.float32 and np.isfinite(arr).all()
        if sorted_match:
            # The independent interpolation can round differently at a float32 midpoint.
            np.testing.assert_allclose(np.sort(arr, axis=1), target, rtol=2e-6, atol=1e-6)

    with np.load(RESULT / "controls" / model / f"{source}.npz") as f:
        assert names == set(f.files)
        for key in names:
            validate(f[key], key.endswith("_rank") or key == "implied_ar")
    if model == "base" and not full:
        validate(np.load(RESULT / "implied/base" / f"{source}.npy"), True)
    if model == "base" and source.startswith("sense"):
        validate(np.load(RESULT / "implied/shuffle" / f"{source}.npy"), True)
    return counts


def overlap():
    with np.load(RESULT / "base/sense.npz") as p, np.load(RESULT / "base/sense_full.npz") as f:
        pos = f["ids"].searchsorted(p["ids"])
        for key in ("ids", "y", "tau", "se"):
            np.testing.assert_array_equal(f[key][pos], p[key])
        m = p["masks"]
        pair = (m.sum(1) == 2) & (m[:, 1:] & m[:, :-1]).any(1)
        idx = np.flatnonzero(pair)
        idx = idx[m[idx].argmax(1).argsort()]
        np.testing.assert_array_equal(m[idx].argmax(1), np.arange(47))
        pi = p["inc"]
        grid = np.searchsorted(f["levels"], f["agg_levels"])
        np.testing.assert_array_equal(f["levels"][grid], f["agg_levels"])
        for key in ("q", "qd", "inc", "abs_max"):
            pred = f[key][pos]
            if key == "inc":
                ref = pi[:, idx]
            elif key == "abs_max":
                pred = pred[:, grid]
                ref = pi[:, m.all(1)][:, 0]
            else:
                ref = p[key]
            assert pred.shape == ref.shape and np.isfinite(pred).all()
            print(
                key,
                "absolute discrepancy / mean absolute value, percent",
                round(float(100 * np.mean(np.abs(pred - ref)) / np.mean(np.abs(ref))), 6),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.full:
        assert check("base", "sense_full") == 18535
        overlap()
        print("Full controls verified")
    else:
        for model in ("base", "chronos2", "timestral"):
            counts = {key: check(model, key) for key in sources()}
            assert (
                counts.pop("sense") == 2048 and len(counts) == 31 and sum(counts.values()) == 7075
            )
            print(model, "pilot controls verified")


if __name__ == "__main__":
    main()
