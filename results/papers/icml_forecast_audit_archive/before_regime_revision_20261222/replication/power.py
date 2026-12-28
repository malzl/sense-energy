"""Descriptive comparison of two one-sided tests of assignment independence."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import beta

from analyse import ALPHA, DEST, STEPS
from diagnosis import boundary, contrast, distance

DRAWS = 2**21 - 1
SEED = 217308
KEY = ["data", "model", "design", "regime", "subset", "epoch"]


def groups():
    batches = defaultdict(list)
    for path in sorted(DEST.glob("*_random*.npz")):
        if not path.stem.endswith(("_random", "_random_mixed")):
            continue
        fields = path.stem.split("_")
        if fields[0] == "ttm":
            _, source, seed, design = fields[:4]
            model = "ttm"
        elif fields[0] == "alloc":
            _, source, model, seed, design = fields[:5]
        else:
            continue
        regime = "mixed" if fields[-1] == "mixed" else "fixed"
        if regime == "fixed" and seed not in {"342", "594"}:
            continue
        with np.load(path) as arrays:
            train, bit = arrays["train"], arrays["bit"]
            for epoch in STEPS:
                if f"cr_{epoch}" not in arrays:
                    continue
                x = contrast(arrays[f"cr_{epoch}"], bit)
                assert np.isfinite(x).all()
                for subset, select in (("fit", train), ("reserved", ~train)):
                    key = (source, model, design, regime, subset, epoch)
                    batches[int(select.sum())].append((dict(zip(KEY, key)), x[select]))
    if not batches:
        raise FileNotFoundError(f"No assignment experiments in {DEST}")
    return batches


def flip_counts(x):
    """Reuse the same independent fair sign draws for all contrasts of length n."""
    n, cols = x.shape
    rng = np.random.default_rng([SEED, n])
    total = x.sum(axis=0)
    weights = np.abs(x)
    # Include mathematical ties conservatively even with different summation orders.
    tol = 4 * np.finfo(float).eps * n * weights.sum(axis=0)
    counts = np.zeros(cols, dtype=np.int64)
    for start in range(0, DRAWS, 4096):
        m = min(DRAWS - start, 4096)
        signs = rng.integers(0, 2, size=(m, n), dtype=np.int8).astype(float)
        signs *= 2
        signs -= 1
        counts += np.sum(signs @ weights >= total - tol, axis=0)
    return counts


def main():
    rows = []
    for n, items in sorted(groups().items()):
        x = np.column_stack([v for _, v in items])
        c = boundary(n, ALPHA)
        counts = flip_counts(x)
        for (row, v), k in zip(items, counts):
            p = (k + 1) / (DRAWS + 1)
            lo = beta.ppf(.005, k, DRAWS + 1 - k) if k else 0.
            hi = beta.ppf(.995, k + 1, DRAWS - k) if k < DRAWS else 1.
            rows.append(dict(**row, n=n, alpha=ALPHA, draws=DRAWS, exceedances=k,
                             mean_p=p, mc_lo99=lo, mc_hi99=hi,
                             mean_reject=int(p <= ALPHA),
                             walk_reject=int(distance(v, c) > 0)))
        print(n, len(items), "comparisons", flush=True)
    table = pd.DataFrame(rows).sort_values(KEY)
    scores = DEST / "scores.csv"
    if scores.exists():
        ref = pd.read_csv(scores).sort_values(KEY)
        for key in KEY + ["n"]:
            assert np.array_equal(table[key], ref[key]), key
        assert np.array_equal(table.walk_reject, ref.cert > 0)
    table.to_csv(DEST / "power_empirical.csv", index=False)
    print(table.groupby(["regime", "subset", "epoch"])[["mean_reject", "walk_reject"]].sum())
    print("99% Monte Carlo intervals containing alpha")
    print(table.query("mc_lo99 <= alpha <= mc_hi99"))


if __name__ == "__main__":
    main()
