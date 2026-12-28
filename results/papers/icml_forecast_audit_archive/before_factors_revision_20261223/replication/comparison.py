"""Reconstruct the loss comparisons from aggregates or regenerate them from fold scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from application import weights

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
KEYS = ["data", "comparison", "epoch", "share"]


def gain(a, b):
    return 100 * (1 - b / a)


def loadfolds(root, src, model, share, rep=0):
    def name(i):
        if rep:
            return f"study_{src}_repeat_{6300 + 10 * rep + i}_70.npz"
        if model == "bolt_time":
            return f"grid_{src}_tiny_{840 + i}_{share}.npz"
        if model == "bolt_history":
            return f"study_{src}_history_{6101 + i}_{share}.npz"
        return f"modern_{src}_{840 + i}_{share}_{model[-1]}.npz"

    arrays = []
    for i in range(5):
        with np.load(root / name(i)) as f:
            arrays.append(
                {
                    k: f[k]
                    for k in f.files
                    if k in ["site", "day", "train", "group", "bit"]
                    or k.startswith(("cr_", "ma_", "pin_"))
                }
            )
    for d in arrays[1:]:
        for k in ("site", "day", "group"):
            np.testing.assert_equal(arrays[0][k], d[k])
    mask = np.stack([d["train"] for d in arrays])
    assert mask.dtype == np.bool_ and (mask.sum(0) == 4).all()
    return arrays


def both(folds, metric):
    m = np.stack([d["train"] for d in folds])[:, :, None, None]
    z = np.stack([d[metric] for d in folds]).astype(float)
    return np.concatenate(((z * m).sum(0) / 4, (z * ~m).sum(0)), axis=-1).reshape(-1, 4)


def measures(root, source):
    """Only pooled losses, split-level summaries and resampling frequencies leave this function."""
    rows = []
    repeated = []
    splits = []
    for src in source:
        for comparison in pd.read_csv(TABLES / "gap_comparison.csv").comparison.unique():
            shares = (
                pd.read_csv(TABLES / "gap_comparison.csv")
                .query("comparison==@comparison")
                .share.unique()
            )
            for share in shares:
                folds = loadfolds(root, src, comparison, share)
                for epoch in [1, 2, 4, 8, 16]:
                    cr = f"cr_{epoch}"
                    rows.append([src, comparison, epoch, share, *both(folds, cr).mean(0)])
                    if comparison != "bolt_time":
                        continue
                    for i, d in enumerate(folds):
                        m = d["train"]
                        v = d[cr].astype(float)
                        b = d["bit"][m].astype(int)
                        aa, ab = v[m][np.arange(len(b)), b].mean(0)
                        ba, bb = v[m][np.arange(len(b)), 1 - b].mean(0)
                        t, u = v[m].mean((0, 1))
                        h, w = v[~m].mean((0, 1))
                        splits.append(
                            [
                                src,
                                epoch,
                                share,
                                i,
                                gain(t, u),
                                gain(h, w),
                                *([aa, ab, ba, bb] if share == 50 else [np.nan] * 4),
                            ]
                        )
        for rep in range(4):
            folds = loadfolds(root, src, "bolt_time", 70, rep)
            d = folds[0]
            series = np.repeat(d["site"], 2)
            for metric in ["cr", "pin", "ma"]:
                x = both(folds, metric + "_16")
                a, b, c, h = x.mean(0)
                units = pd.DataFrame(x).groupby(series).mean().to_numpy()
                r, w = gain(units[:, 0], units[:, 1]), gain(units[:, 2], units[:, 3])
                pair = []
                for block in (14, 28):
                    ar, br, aw, bw = weights(
                        d["group"].repeat(2), d["day"].ravel(), x, block=block
                    ).T
                    pair.append(((br > ar) & (bw < aw)).mean())
                repeated.append(
                    [
                        src,
                        rep,
                        metric,
                        a,
                        b,
                        c,
                        h,
                        gain(a, b),
                        gain(c, h),
                        *pair,
                        len(r),
                        sum(w > r),
                        sum((r < 0) & (w > 0)),
                        sum((r > 0) & (w < 0)),
                    ]
                )
    return {
        "loss_levels": pd.DataFrame(rows, columns=KEYS + ["train1", "train2", "held1", "held2"]),
        "reversal_checks": pd.DataFrame(
            repeated,
            columns=[
                "data",
                "rep",
                "score",
                "train1",
                "train2",
                "held1",
                "held2",
                "reused",
                "withheld",
                "joint14",
                "joint28",
                "series",
                "positive_gap",
                "early_to_late",
                "late_to_early",
            ],
        ),
        "single_fit": pd.DataFrame(
            splits,
            columns=[
                "data",
                "epoch",
                "share",
                "fold",
                "reused",
                "withheld",
                "aa",
                "ab",
                "ba",
                "bb",
            ],
        ),
    }


def timings(root, sources):
    """Elapsed training seconds. Reproductions will differ across runs and devices."""
    rows = []
    for src in sources:
        for i in range(5):
            for share in (10, 30, 50, 70, 90):
                with np.load(root / f"grid_{src}_tiny_{840 + i}_{share}.npz") as f:
                    rows.append((src, i, share, float(f["seconds_16"])))
    return pd.DataFrame(rows, columns=["data", "fold", "share", "seconds_16"])


def compare():
    v = pd.read_csv(TABLES / "gap_comparison.csv").merge(
        pd.read_csv(TABLES / "loss_levels.csv"), on=KEYS, validate="1:1"
    )
    assert len(v) == 90
    np.testing.assert_allclose(v.reused, gain(v.train1, v.train2), atol=1e-6)
    np.testing.assert_allclose(v.withheld, gain(v.held1, v.held2), atol=1e-6)
    v = v[v.share != 50].copy()
    e = (v.m11 + v.m21) / 2
    v["baseline"] = gain(e, (v.m12 + v.m22) / 2)
    v["linear"] = 100 * (2 * v.share / 100 - 1) * v.g / e
    v["pred_reused"] = v.baseline - v.prediction
    v["tr_error"] = v.pred_reused - v.reused
    v["ho_error"] = v.baseline - v.withheld
    v["zero_error"] = abs(v.measured)
    v["full_error"] = abs(v.prediction - v.measured)
    v["linear_error"] = abs(v.linear - v.measured)
    v["paired_difference"] = v.linear_error - v.full_error
    v["abs_gap"] = (v.held1 - v.held2) - (v.train1 - v.train2)
    v["abs_estimate"] = (2 * v.share / 100 - 1) * v.g
    v["abs_error"] = abs(v.abs_estimate - v.abs_gap)
    v["observed"] = v.reused * v.withheld < 0
    v["flagged"] = v.baseline * v.pred_reused < 0
    v["linear_flagged"] = v.baseline * (v.baseline - v.linear) < 0
    np.testing.assert_allclose(v.prediction - v.measured, v.ho_error - v.tr_error, atol=1e-7)
    return v


def choices(d):
    rows = []
    for method, score in [
        ("early", -np.ones(len(d))),
        ("midnight", np.ones(len(d))),
        ("training", d.reused),
        ("balanced", d.baseline),
        ("adjusted", d.reused + d.prediction),
        ("adjusted_linear", d.reused + d.linear),
    ]:
        wrong = (score * d.withheld) < 0
        rows.append([method, len(d), sum(~wrong), np.where(wrong, abs(d.withheld), 0).mean()])
    return pd.DataFrame(rows, columns=["choice", "n", "correct", "excess"])


def onefit():
    """Compare two fits of identical size per split, each used separately.
    The reference uses only OTHER folds, with overlapping training records.
    """
    s = pd.read_csv(TABLES / "single_fit.csv")
    keys = ["data", "epoch", "fold"]
    a = s[s.share != 50][keys + ["share", "reused", "withheld"]].merge(
        s[s.share == 50][keys + ["aa", "ab", "ba", "bb"]], on=keys, validate="m:1"
    )
    p = a.share / 100
    a["balanced"] = gain(a.aa + a.ba, a.ab + a.bb)
    a["projection"] = a.balanced - gain(p * a.aa + (1 - p) * a.ba, p * a.ab + (1 - p) * a.bb)
    a["linear"] = 100 * (2 * p - 1) * (a.ab - a.aa + a.ba - a.bb) / (a.aa + a.ba)
    a["direct"] = a.withheld - a.reused
    for use in ["reused", "withheld"]:
        a["other_" + use] = (
            a.groupby(["data", "epoch", "share"])[use].transform("sum") - a[use]
        ) / 4
    a["reference"] = a.other_withheld - a.other_reused
    a["truth"] = a.other_reused * a.other_withheld < 0
    for m in ["projection", "linear", "direct"]:
        a[m + "_error"] = abs(a[m] - a.reference)
        winner = a.withheld if m == "direct" else a.balanced
        a[m + "_flag"] = (winner * (winner - a[m])) < 0
        a[m + "_excess"] = np.where(winner * a.other_withheld < 0, abs(a.other_withheld), 0)
    return a


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--scores", type=Path)
    arg.add_argument("--write", action="store_true")
    arg.add_argument("--out", type=Path)
    args = arg.parse_args()
    if args.scores:
        if args.write:
            timings(args.scores, ["sense", "uci"]).to_csv(
                TABLES / "training_seconds.csv", index=False
            )
        for name, f in measures(args.scores, ["uci", "sense"] if args.write else ["uci"]).items():
            path = TABLES / (name + ".csv")
            if args.write:
                f.to_csv(path, index=False)
            else:
                pd.testing.assert_frame_equal(
                    f,
                    pd.read_csv(path).query("data=='uci'").reset_index(drop=True),
                    atol=1e-5,
                    rtol=1e-5,
                )
    v = compare()
    last = v.query("epoch==16 and comparison=='bolt_time'")
    for a in [v, v[v.epoch == 16], last]:
        print(
            len(a),
            a[["zero_error", "linear_error", "full_error", "paired_difference", "abs_error"]]
            .mean()
            .round(4)
            .to_list(),
            (a.paired_difference > 0).sum(),
            a.abs_gap.abs().mean(),
        )
    print(choices(last))
    print(
        v.groupby("comparison")[
            ["zero_error", "linear_error", "full_error", "paired_difference"]
        ].mean()
    )
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        v.to_csv(args.out / "paired_errors.csv", index=False)
        choices(last).to_csv(args.out / "choices.csv", index=False)
        onefit().to_csv(args.out / "matched_budget.csv", index=False)
