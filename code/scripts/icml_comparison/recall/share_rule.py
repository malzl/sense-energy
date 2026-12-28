"""Compare the proposed rule with the four mean scores in the draft. No training."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
SCORES = ROOT / "results/experiments/icml_comparison/recall"
TABLES = ROOT / "results/papers/icml_forecast_audit/replication/tables"
OUT = SCORES / "share_rule"
KEY = ["data", "comparison", "epoch"]
LEVELS = KEY + ["share"]
STEPS = (1, 2, 4, 8, 16)


def get_path(src, model, share, i):
    if model == "bolt_time":
        return SCORES / f"grid_{src}_tiny_{840 + i}_{share}.npz"
    if model == "bolt_history":
        return SCORES / f"study_{src}_history_{6101 + i}_{share}.npz"
    return SCORES / f"modern_{src}_{840 + i}_{share}_{model[-1]}.npz"


def load():
    ref = pd.read_csv(TABLES / "gap_comparison.csv")
    assert len(ref) == 90 and not ref.duplicated(LEVELS).any()
    parts, singles = [], []
    for (src, model, share), group in ref.groupby(["data", "comparison", "share"]):
        scores, masks, bits = [], [], []
        assert sorted(group.epoch) == list(STEPS)
        for i in range(5):
            with np.load(get_path(src, model, share, i), allow_pickle=False) as d:
                if i == 0:
                    site, day = d["site"], d["day"]
                np.testing.assert_array_equal(site, d["site"])
                np.testing.assert_array_equal(day, d["day"])
                masks.append(d["train"])
                bits.append(d["bit"].astype(int))
                if share == 50:
                    assert d["tagged"][d["train"]].all()
                scores.append(np.stack([d[f"cr_{e}"] for e in STEPS]).astype(float))
        mask = np.stack(masks)
        assert mask.dtype == bool and (mask.sum(0) == 4).all()
        scores = np.stack(scores).transpose(1, 0, 2, 3, 4)
        assert np.isfinite(scores).all() and scores.shape == (5, 5, len(site), 2, 2)
        for epoch, cr in zip(STEPS, scores, strict=True):
            tr, ho = (cr[a].reshape(-1, 2).mean(0) for a in (mask, ~mask))
            parts.append([src, model, epoch, share, *tr, *ho])
            if share == 50:
                for i, row in enumerate(cr):
                    # Only use mean loss on this split. No setting-specific estimates.
                    r = 100 * (1 - row[mask[i]].mean() / row[~mask[i]].mean())
                    ix = np.flatnonzero(mask[i])
                    bit = bits[i][ix]
                    a, b = row[ix, bit].mean(axis=0)
                    c, h = row[ix, 1 - bit].mean(axis=0)
                    np.testing.assert_allclose((a + b + c + h) / 4, row[mask[i]].mean())
                    singles.append([src, model, epoch, i, r, a, b, c, h])
    means = pd.DataFrame(parts, columns=LEVELS + ["train1", "train2", "held1", "held2"])
    d = ref.merge(means, on=LEVELS, validate="1:1")
    d["R"] = 100 * (1 - (d.train1 + d.train2) / (d.held1 + d.held2))
    np.testing.assert_allclose(100 * (1 - d.train2 / d.train1), d.reused, atol=1e-6)
    np.testing.assert_allclose(100 * (1 - d.held2 / d.held1), d.withheld, atol=1e-6)
    np.testing.assert_allclose(d.measured, d.withheld - d.reused, atol=1e-8)
    base = pd.read_csv(TABLES / "score_reuse.csv").rename(columns={"passes_or_updates": "epoch"})
    scores = ["train1", "train2", "held1", "held2"]
    a = d[d.share == 70].set_index(KEY).sort_index()
    b = base[base.comparison != "lora"].set_index(KEY).sort_index()
    pd.testing.assert_frame_equal(a[scores], b[scores], atol=1e-7)
    s = d.share / 100
    d["x"] = (2 * s - 1) * d.R
    d["zero"] = 0.0
    d["constant_one"] = d.x
    d["multiplier"] = d.measured / d.x.replace(0, np.nan)
    p = 100 * (
        (s * d.m12 + (1 - s) * d.m22) / (s * d.m11 + (1 - s) * d.m21)
        - (d.m12 + d.m22) / (d.m11 + d.m21)
    )
    np.testing.assert_allclose(d.prediction, p, atol=1e-7)
    return d, pd.DataFrame(singles, columns=KEY + ["fold", "Rsingle", "a", "b", "c", "h"])


def slope(d, x="x"):
    return d[x].dot(d.measured) / d[x].dot(d[x])


def transfer(d, x="x", factor="data"):
    # All rows for the destination dataset (or comparison) are excluded together.
    k = {c: slope(d[d[factor] != c], x) for c in d[factor].unique()}
    return d[factor].map(k) * d[x]


def summarize(d, cols):
    def mae(y):
        return {c: (y[c] - y.measured).abs().mean() for c in cols}

    rows = []
    for name, q in [
        ("all", d),
        ("equal", d[d.share == 50]),
        ("unequal", d[d.share != 50]),
        ("70%", d[d.share == 70]),
        ("16 unequal", d[(d.epoch == 16) & (d.share != 50)]),
        ("16 Bolt time", d[(d.epoch == 16) & (d.share != 50) & (d.comparison == "bolt_time")]),
    ]:
        if not len(q):
            continue
        rows.append(dict(group=name, n=len(q), **mae(q)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    d, folds = load()
    d["descriptive"] = slope(d) * d.x
    d["other_data"] = transfer(d)
    d["other_comparison"] = transfer(d, factor="comparison")
    d.to_csv(OUT / "means.csv", index=False)
    cols = ["zero", "prediction", "constant_one", "descriptive", "other_data", "other_comparison"]
    summary = summarize(d, cols)
    summary.to_csv(OUT / "all.csv", index=False)
    print(summary.round(3).to_string(index=False))
    by = []
    for group in ["data", "comparison", "epoch", "share"]:
        for name, y in d[d.share != 50].groupby(group):
            by.append(
                dict(
                    group=group,
                    name=name,
                    n=len(y),
                    coefficient=slope(y),
                    error_p=(y.prediction - y.measured).abs().mean(),
                    error_rule=(y.other_data - y.measured).abs().mean(),
                )
            )
    pd.DataFrame(by).to_csv(OUT / "subgroups.csv", index=False)
    print("Slope overall", slope(d))
    for group in ["data", "comparison", "epoch", "share"]:
        print(group, [(k, round(slope(y), 3)) for k, y in d[d.share != 50].groupby(group)])
    print(
        "Epoch 16\n",
        d.query("epoch==16 and share!=50")[
            [
                "data",
                "comparison",
                "share",
                "R",
                "measured",
                "prediction",
                "other_data",
                "multiplier",
            ]
        ]
        .round(2)
        .to_string(index=False),
    )
    b = d[d.comparison.str.startswith("bolt")].copy()
    baseline = b[b.share == 50][KEY + ["R"]].rename(columns={"R": "R50"})
    b = b.merge(baseline, on=KEY, validate="m:1")
    b["x50"] = (b.share / 50 - 1) * b.R50
    b["other_data50"] = transfer(b, "x50")
    b["other_data"] = transfer(b)
    # A different operational comparison: use only the pooled scores of a
    # single balanced split, across all five options for that split.
    g = b.merge(folds, on=KEY, validate="m:m")
    g["xs"] = (g.share / 50 - 1) * g.Rsingle
    g["single50"] = transfer(g, "xs")
    s = g.share / 100
    g["Psingle"] = 100 * (
        (s * g.b + (1 - s) * g.h) / (s * g.a + (1 - s) * g.c) - (g.b + g.h) / (g.a + g.c)
    )
    assert np.allclose(g[g.share == 50].Psingle, 0)
    assert len(g) == 350
    # For the issue-time task, also allow for differences in difficulty
    # already present before fine-tuning on the original fold split.
    it = g[(g.comparison == "bolt_time") & (g.share != 50)].copy()
    for src in ("sense", "uci"):
        with np.load(SCORES / f"future_{src}_tiny_718_issue_random_future.npz") as init:
            pre = init["cr_0"]
            for i in range(5):
                with np.load(get_path(src, "bolt_time", 50, i)) as fold:
                    for col in ["day", "site"]:
                        np.testing.assert_array_equal(init[col], fold[col])
                    mask = fold["train"]
                    q = (it.data == src) & (it.fold == i)
                    it.loc[q, "pre_ratio"] = pre[mask].mean() / pre[~mask].mean()
    it["xs_adj"] = (it.share / 50 - 1) * 100 * (1 - (1 - it.Rsingle / 100) / it.pre_ratio)
    it["adjusted"] = transfer(it, "xs_adj")
    it["unadjusted"] = transfer(it, "xs")
    assert len(it) == 200 and it.pre_ratio.notna().all()
    it.to_csv(OUT / "adjusted.csv", index=False)
    print("Adjusted split (issue times only):")
    print(summarize(it, ["Psingle", "unadjusted", "adjusted"]).round(3).to_string(index=False))
    g.to_csv(OUT / "single.csv", index=False)
    results = summarize(
        g, ["zero", "prediction", "other_data", "other_data50", "single50", "Psingle"]
    )
    results["n"] = results.n // 5
    results.to_csv(OUT / "bolt.csv", index=False)
    print(results.round(3).to_string(index=False))
    print("50% transfer slope", [(k, slope(y, "x50")) for k, y in b.groupby("data")])
    print("single split slope", [(k, slope(y, "xs")) for k, y in g.groupby("data")])


if __name__ == "__main__":
    main()
