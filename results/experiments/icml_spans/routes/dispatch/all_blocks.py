"""Re-optimise a single continuous block over the same 28 forecast trajectories.

Every duration from four to 48 slots is allowed. Only aggregate paired
comparisons leave memory. Requires online_dispatch.py and order_and_delay.py
results, which we independently reproduce before saving the table.
"""

import sys

from online_dispatch import (
    BASE,
    HERE,
    B,
    T,
    daily,
    forward,
    njit,
    np,
    pd,
    raw_history,
    summarize,
    threshold,
)
from order_and_delay import delayed

COUNT = sum(T - k + 1 for k in range(4, T + 1))
K = np.repeat(np.arange(4, T + 1), np.arange(T - 3, 0, -1))
assert len(K) == COUNT == 1035


@njit
def scores(paths):
    prefix, suffix = np.zeros(T + 1), np.zeros(T + 1)
    total = np.zeros(COUNT)
    for y in paths:
        for i in range(T):
            prefix[i + 1] = max(prefix[i], y[i])
            suffix[T - i - 1] = max(suffix[T - i], y[T - i - 1])
        peak = prefix[T]
        j = 0
        for k in range(4, T + 1):
            power = B / k
            for i in range(T - k + 1):
                # Empty prefix and suffix have maximum zero. A full day
                # therefore gives min(peak,B/48), including on all-zero days.
                total[j] += min(power, peak - max(prefix[i], suffix[i + k]))
                j += 1
    return total * 100.0 / len(paths)


@njit
def select(paths, y):
    means = np.empty((len(y), 4))
    for day in range(len(y)):
        prediction = scores(paths[day])
        truth = scores(y[day : day + 1])
        best = prediction.max()
        okay = prediction >= best - 1.0e-10
        means[day, 0] = truth[okay].mean() if best > 1.0e-10 else 0.0
        short = (K == 4) | (K == 8)
        target = prediction[short].max()
        means[day, 1] = (
            truth[short & (prediction >= target - 1.0e-10)].mean() if target > 1.0e-10 else 0.0
        )
        means[day, 2] = truth.max()
        means[day, 3] = 100.0 * (K[okay] > 8).mean() if best > 1.0e-10 else 0.0
    return means


def checks():
    y = np.random.default_rng(413).uniform(0.0, 2.0, (64, T))
    y[:4] = 0.0
    y[1, 0] = 0.001
    y[2] = 0.04
    y[3, [0, -1]] = 1.0
    v = np.stack([scores(row[None, :]) for row in y])
    j = 0
    for k in range(4, T + 1):
        for start in range(T - k + 1):
            after = y.copy()
            after[:, start : start + k] = np.maximum(0, after[:, start : start + k] - B / k)
            np.testing.assert_allclose(v[:, j], 100 * (y.max(1) - after.max(1)), atol=1.0e-10)
            j += 1
    assert j == COUNT
    np.testing.assert_allclose(v[:4, -1], [0.0, 0.1, 100 * B / T, 100 * B / T], atol=1e-10)
    print("All 1035 blocks checked by direct subtraction on 64 days.", flush=True)


def run(domain):
    from dispatch import uniform

    root = BASE / "local" / domain / "test"
    meta = pd.read_csv(root / "index.csv")
    y = np.load(root / "y.npy", mmap_mode="r")
    history, _ = raw_history(domain, meta, y)
    original = pd.read_csv(HERE / f"delay_{domain}.csv")
    cases = {"t2": history}
    if domain == "nhs":
        cases["archive"] = np.load(root / "daily.npy", mmap_mode="r")
    masks = {"full": np.ones(len(meta), bool)}
    if domain == "nhs":
        masks["acute"] = meta.acute.to_numpy()
    tables = []
    upper = threshold(y, 0.2)
    hindsight = uniform(y)
    for mode, paths in cases.items():
        print(domain, mode, flush=True)
        block, short, perfect, long = select(paths, y).T
        np.testing.assert_allclose(perfect, hindsight, atol=1.0e-10, rtol=0)
        assert np.all(perfect >= block - 1.0e-10)
        assert np.all(upper >= perfect - 1.0e-10)
        out = {
            "all_blocks": block,
            "short_menu": short,
            "instant": forward(y, daily(paths)[:, 0])[0],
            "one_slot_delay": forward(y, delayed(paths), 1)[0],
            "best_block_oracle": perfect,
            "dispatch_oracle": upper,
        }
        for sample, mask in masks.items():
            n_long = pd.Series(long[mask]).groupby(meta.j.to_numpy()[mask]).mean().mean()
            for name in (
                "short_menu",
                "instant",
                "one_slot_delay",
                "best_block_oracle",
                "dispatch_oracle",
            ):
                for base in (
                    ["all_blocks", "short_menu"]
                    if name in ("instant", "one_slot_delay")
                    else ["all_blocks"]
                ):
                    data = {
                        a: {"reduction": out[z][mask]}
                        for a, z in [("test", name), ("history", base)]
                    }
                    row = summarize(meta[mask], data).query('method=="test"').copy()
                    row["domain"], row["sample"], row["forecast"] = domain, sample, mode
                    row["method"], row["ref"] = name, base
                    row["ref_mean"] = row["mean"] - row["diff"]
                    row["pct_over_four_hours"] = n_long
                    if base == "short_menu":
                        ref = original[
                            (original["sample"] == sample)
                            & (original.forecast == mode)
                            & (original.method == name)
                            & (original.ref == "block")
                        ].iloc[0]
                        keys = ["mean", "ref_mean", "diff", "low", "high"]
                        np.testing.assert_allclose(
                            row.iloc[0][keys].astype(float),
                            ref[keys].astype(float),
                            atol=1e-9,
                            rtol=0,
                        )
                    tables.append(row)
    result = pd.concat(tables, ignore_index=True)
    print(
        result.query('ref=="all_blocks"')[
            [
                "domain",
                "sample",
                "forecast",
                "method",
                "mean",
                "ref_mean",
                "diff",
                "low",
                "high",
                "pct_over_four_hours",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    result.to_csv(HERE / f"blocks_{domain}.csv", index=False, mode="x")


if __name__ == "__main__":
    checks()
    for domain in sys.argv[1:]:
        assert domain in ("nhs", "electricity")
        run(domain)
