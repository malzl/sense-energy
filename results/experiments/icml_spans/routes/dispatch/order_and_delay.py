"""Measure sensitivity to control delay and to forgetting the forecast order.

Run after online_dispatch.py with the same domains. Only the trajectories
used to select the threshold are reordered. All policies are evaluated on
the actual chronological sequence with no knowledge of the remaining day.
"""

import sys

from online_dispatch import (
    BASE,
    HERE,
    choose,
    daily,
    forward,
    njit,
    np,
    pd,
    raw_history,
    reductions,
    summarize,
    train,
)


@njit
def delayed(paths):
    levels = np.empty(len(paths))
    for j in range(len(paths)):
        levels[j] = train(paths[j], 1)[0]
    return levels


def run(domain):
    root = BASE / "local" / domain / "test"
    meta = pd.read_csv(root / "index.csv")
    y = np.load(root / "y.npy", mmap_mode="r")
    history, _ = raw_history(domain, meta, y)
    original = pd.read_csv(HERE / f"online_{domain}.csv")
    scores = {"t2": history}
    if domain == "nhs":
        scores["archive"] = np.load(root / "daily.npy", mmap_mode="r")
    tables = []
    for mode, paths in scores.items():
        print(domain, mode, flush=True)
        action = daily(paths)[:, 0]
        ranked = np.sort(paths, axis=2)
        policies = {
            "block": choose(reductions(paths), reductions(y))["either"],
            "instant": forward(y, action)[0],
            "one_slot_delay": forward(y, delayed(paths), 1)[0],
            "ascending": forward(y, daily(ranked)[:, 0])[0],
            "descending": forward(y, daily(ranked[:, :, ::-1].copy())[:, 0])[0],
        }
        masks = {"full": np.ones(len(meta), bool)}
        if domain == "nhs":
            masks["acute"] = meta.acute.to_numpy()
        for sample, mask in masks.items():
            ref = original[
                (original["sample"] == sample)
                & (original.method == "rolling_" + mode)
                & (original.ref == "block_" + mode)
            ].iloc[0]
            for name in ("instant", "one_slot_delay", "ascending", "descending"):
                for base in ("block", "instant"):
                    if name == base:
                        continue
                    data = {
                        a: {"reduction": policies[z][mask]}
                        for a, z in [("test", name), ("history", base)]
                    }
                    row = summarize(meta[mask], data).query('method=="test"').copy()
                    row["domain"], row["sample"], row["forecast"] = domain, sample, mode
                    row["method"], row["ref"] = name, base
                    row["ref_mean"] = row["mean"] - row["diff"]
                    if name == "instant" and base == "block":
                        keys = ["mean", "ref_mean", "diff", "low", "high"]
                        np.testing.assert_allclose(
                            row.iloc[0][keys].astype(float),
                            ref[keys].astype(float),
                            atol=1e-10,
                            rtol=0,
                        )
                    tables.append(row)
    result = pd.concat(tables, ignore_index=True)
    print(
        result[
            [
                "domain",
                "sample",
                "forecast",
                "method",
                "ref",
                "mean",
                "ref_mean",
                "diff",
                "low",
                "high",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    result.to_csv(HERE / f"delay_{domain}.csv", index=False, mode="x")


if __name__ == "__main__":
    for domain in sys.argv[1:]:
        assert domain in ("nhs", "electricity")
        run(domain)
