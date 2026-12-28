"""One or two equal blocks chosen before the day from 28 forecast paths.

Clinical sites use the archived time and temperature forecasts. Portugal
uses weekday/weekend profiles through t-2. No within-day feedback is allowed.
Only aggregate results are written. Run after all_blocks.py.
"""

import sys

from all_blocks import K as SINGLE_K
from all_blocks import scores as single_scores
from online_dispatch import BASE, HERE, B, T, njit, np, pd, summarize, threshold

S = len(SINGLE_K)
PAIRS = [
    (k, i, j)
    for k in range(4, T + 1, 2)
    for i in range(T - k)
    for j in range(i + k // 2 + 1, T - k // 2 + 1)
]
D = len(PAIRS)
K = np.r_[SINGLE_K, np.asarray(PAIRS)[:, 0]]
SPLIT = np.arange(S + D) >= S
SHORT = (K == 4) | (K == 8)
EVEN = K % 2 == 0
SETS = {
    "two_single": (K == 4) & ~SPLIT,
    "two_split": K == 4,
    "four_single": (K == 8) & ~SPLIT,
    "four_split": K == 8,
    "short_single": SHORT & ~SPLIT,
    "short_split": SHORT,
    "all_single": ~SPLIT,
    "even_single": EVEN & ~SPLIT,
    "even_split": EVEN,
    "all_split": K >= 4,
}
INDEX = np.concatenate([np.flatnonzero(m) for m in SETS.values()])
BOUNDS = np.cumsum([0] + [int(m.sum()) for m in SETS.values()])
assert int(SETS["short_single"].sum()) == 86
assert int(SETS["short_split"].sum()) == 86 + 990 + 820
assert sum((T - k) * (T - k + 1) // 2 for k in range(4, T + 1, 2)) == D
TOL = 1.0e-10


@njit
def split_scores(paths):
    prefix, suffix = np.zeros(T + 1), np.zeros(T + 1)
    values = np.zeros(D)
    for y in paths:
        for i in range(T):
            prefix[i + 1] = max(prefix[i], y[i])
            suffix[T - i - 1] = max(suffix[T - i], y[T - i - 1])
        peak = prefix[-1]
        offset = 0
        for k in range(4, T, 2):
            h = k // 2
            limit = B / k
            for i in range(T - k):
                # Before the first block, between the blocks, after the second.
                # If an uncovered position reaches the peak, the gain is zero
                # at every later second start, so we can skip those positions.
                between = prefix[i]
                if between < peak:
                    for m in range(T - k - i):
                        j = i + h + 1 + m
                        between = max(between, y[j - 1])
                        if between >= peak:
                            break
                        values[offset + m] += min(limit, peak - max(between, suffix[j + h]))
                offset += T - k - i
        assert offset == D
    return values * 100.0 / len(paths)


@njit
def evaluate(paths, y):
    # Return the realised mean over tied optimal schedules, the fraction
    # selecting a split, and their counterparts with perfect foresight.
    out = np.zeros((len(paths), len(BOUNDS) - 1, 4))
    for day in range(len(paths)):
        pred = np.concatenate((single_scores(paths[day]), split_scores(paths[day])))
        actual = np.concatenate((single_scores(y[day : day + 1]), split_scores(y[day : day + 1])))
        for menu in range(len(BOUNDS) - 1):
            ids = INDEX[BOUNDS[menu] : BOUNDS[menu + 1]]
            v, w = 0.0, 0.0
            for j in ids:
                v = max(v, pred[j])
                w = max(w, actual[j])
            n = 0
            m = 0
            for j in ids:
                if v > TOL and pred[j] >= v - TOL:
                    out[day, menu, 0] += actual[j]
                    out[day, menu, 1] += 100.0 * (j >= S)
                    n += 1
                if w > TOL and actual[j] >= w - TOL:
                    out[day, menu, 2] += actual[j]
                    out[day, menu, 3] += 100.0 * (j >= S)
                    m += 1
            if n:
                out[day, menu, 0] /= n
                out[day, menu, 1] /= n
            if m:
                out[day, menu, 2] /= m
                out[day, menu, 3] /= m
    return out


def checks():
    rng = np.random.default_rng(433)
    y = rng.uniform(0.0, 2.0, (64, T))
    y[24:] = np.round(y[24:], 1)
    y[:5] = 0.0
    y[1, [0, -1]] = 1.0
    y[2] = 0.04
    y[3, [0, 3]] = 1.0
    y[4, [7, 8, 35, 36]] = 1.0
    direct = np.empty((len(y), D))
    for idx, (k, i, j) in enumerate(PAIRS):
        h = k // 2
        assert i + h < j and j + h <= T
        after = y.copy()
        after[:, i : i + h] -= B / k
        after[:, j : j + h] -= B / k
        direct[:, idx] = 100.0 * (y.max(1) - np.maximum(after, 0).max(1))
    by_day = np.stack([split_scores(row[None, :]) for row in y])
    np.testing.assert_allclose(by_day, direct, rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(split_scores(y), direct.mean(0), rtol=0, atol=1.0e-10)
    np.testing.assert_allclose(direct[:5].max(1), [0.0, 20.0, 0.0, 20.0, 20.0], atol=1.0e-10)
    # Independent checks of all menus and ties, including zero and plateau paths.
    path_ids = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [5, 11, 26], [4, 38, 7]])
    obs = np.array([3, 5, 4, 0, 30])
    table = np.column_stack([np.stack([single_scores(row[None, :]) for row in y]), direct])
    got = evaluate(y[path_ids], y[obs])
    for m, mask in enumerate(SETS.values()):
        for day, idx in enumerate(obs):
            levels = table[path_ids[day]].mean(0)
            for col, z in enumerate([levels, table[idx]]):
                best = z[mask].max()
                ok = mask & (z >= best - TOL)
                truth = (
                    [table[idx, ok].mean(), 100.0 * SPLIT[ok].mean()] if best > TOL else [0.0, 0.0]
                )
                np.testing.assert_allclose(
                    got[day, m, 2 * col : 2 * col + 2], truth, rtol=0, atol=1.0e-9
                )
    print("Verified direct subtraction for", D, "splits on 64 days and all tie rules.", flush=True)


def run(domain):
    root = BASE / "local" / domain / "test"
    meta = pd.read_csv(root / "index.csv")
    y = np.load(root / "y.npy", mmap_mode="r")
    paths = np.load(root / "daily.npy", mmap_mode="r")
    mode = "archive" if domain == "nhs" else "t2"
    assert paths.shape == (len(meta), 28, T) and y.shape == (len(meta), T)
    print(domain, mode, len(y), flush=True)
    scores = evaluate(paths, y)
    upper = threshold(y, 0.2)
    assert np.all(scores[:, :, 0] <= scores[:, :, 2] + 1e-8)
    assert np.all(scores[:, :, 2] <= upper[:, None] + 1.0e-8)
    data = {name: scores[:, m, :] for m, name in enumerate(SETS)}
    comparisons = [
        ("two_split", "two_single"),
        ("four_split", "four_single"),
        ("short_single", "all_single"),
        ("short_split", "short_single"),
        ("short_split", "all_single"),
        ("even_split", "even_single"),
        ("even_split", "all_single"),
        ("all_split", "all_single"),
        ("all_split", "short_split"),
    ]
    for name, base in comparisons:
        if np.all(~SETS[base] | SETS[name]):
            assert np.all(data[name][:, 2] >= data[base][:, 2] - 1e-8)
    masks = {"full": np.ones(len(meta), bool)}
    if domain == "nhs":
        masks["acute"] = meta.acute.to_numpy()
    original = pd.read_csv(HERE / f"blocks_{domain}.csv")
    rows = []
    for sample, mask in masks.items():
        prev = original[(original["sample"] == sample) & (original.forecast == mode)]

        def avg(values, mask=mask):
            return pd.Series(values[mask]).groupby(meta.j.to_numpy()[mask]).mean().mean()

        for scenario, col in [("forecast", 0), ("oracle", 2)]:
            for name, base in comparisons:
                inputs = {
                    a: {"reduction": data[z][mask, col]}
                    for a, z in [("test", name), ("history", base)]
                }
                row = summarize(meta[mask], inputs).query('method=="test"').copy()
                row["domain"], row["sample"], row["forecast"], row["scenario"] = (
                    domain,
                    sample,
                    mode,
                    scenario,
                )
                row["method"], row["ref"] = name, base
                row["ref_mean"] = row["mean"] - row["diff"]
                row["actions"] = int(SETS[name].sum())
                row["ref_actions"] = int(SETS[base].sum())
                row["pct_split"] = avg(data[name][:, col + 1])
                row["ref_pct_split"] = avg(data[base][:, col + 1])
                if name == "short_single" and base == "all_single" and col == 0:
                    ref = prev[prev.method == "short_menu"].iloc[0]
                    keys = ["mean", "ref_mean", "diff", "low", "high"]
                    np.testing.assert_allclose(
                        row.iloc[0][keys].astype(float), ref[keys].astype(float), atol=1e-9, rtol=0
                    )
                if base == "all_single" and col == 2:
                    ref = prev[prev.method == "best_block_oracle"].iloc[0]
                    np.testing.assert_allclose(row["ref_mean"], ref["mean"], atol=1e-9, rtol=0)
                rows.append(row)
    result = pd.concat(rows, ignore_index=True)
    print(
        result.query('method in ["short_split","all_split"]')[
            [
                "domain",
                "sample",
                "scenario",
                "method",
                "ref",
                "mean",
                "ref_mean",
                "diff",
                "low",
                "high",
                "pct_split",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    result.to_csv(HERE / f"two_windows_{domain}.csv", index=False, mode="x")


if __name__ == "__main__":
    checks()
    for task in sys.argv[1:]:
        assert task in ("nhs", "electricity")
        run(task)
