"""The size term predicted from gradients against the bias that is left after training at both origins (PROTOCOL.md, part L).

With equal training at both origins, the optimism at origin t after E passes is estimated as
    rate * sum over passes of clip / batch * mean over targets and trained origins u of < grad S(t), grad l(u) / (sqrt(v) + eps) >,
interpolated between the passes at which the products were taken (size_term.py). If the origin alternated, the distance
term cancels, so the difference between the two compared origins is the size term alone. With random origins it cancels
only approximately, and `kept_ends` gives the share for the two compared origins as the only training origins.

The intervals of the estimates come from a bootstrap over the 64 targets. `top3` is the part of the estimated optimism at
the earlier origin that the three largest targets supply, in per cent.

    python size_report.py          # writes tables/size_terms.csv, aggregates only
"""

import design as D
import numpy as np
import pandas as pd
from report import TABLES

RATE, BATCH, DRAWS = 1e-5, 128, 10_000
CLEAR = [
    ("t0", "cases"),
    ("t3", "cases"),
    ("tfm25", "gfc12"),
]  # named in the protocol before the replays


def by_target(f, end):
    """Optimism of every target (rows) at the earlier and the later origin after `end` passes, from one replay."""
    stages = np.eye(len(f["at"]))
    weight = np.array([np.interp(np.arange(end), f["at"], row).sum() for row in stages])
    return RATE / BATCH * np.einsum("k,kit->it", weight * f["clip"], f["dots"].mean(3))


def predicted(f, end):
    """The same as a mean over the targets."""
    return by_target(f, end).mean(0)


def interval(x):
    return np.quantile(x, (0.025, 0.975))


def main():
    factors = pd.read_csv(TABLES / "factors.csv").query("axis == 'origin'")
    rows, rng = [], np.random.default_rng(20261223)
    for path in sorted((D.OUT / "gradients").glob("size-*.npz")):
        _, model, src, *arm = path.stem.split("-")
        planned = model == "tfm25"
        with np.load(path) as z:
            f = {k: z[k] for k in ("dots", "clip", "cr", "train", "at", "drift")}
        assert f["drift"] < 0.02, (path, f["drift"])
        trained = arm[0] if planned else "both"
        dots = (
            f["dots"] if trained != "early" else f["dots"][..., :1]
        )  # targets trained at the earlier origin only
        q = factors[
            (factors.study == ("confirm" if planned else "domains"))
            & (factors.model == model)
            & (factors.src == src)
            & (factors.trained == trained)
        ]
        for k, e in enumerate(f["at"][1:], 1):
            m = q[(q.passes == e) & (q.setting == ("all" if planned else str(e)))]
            assert len(m) == 1, (model, src, trained, e, len(m))
            m = m.iloc[0]
            each = by_target(f | {"dots": dots}, e)
            r = each.mean(0)
            ends = predicted(f | {"dots": dots[..., [0, -1]]}, e)
            inside = f["cr"][k].astype(float)[f["train"]].mean(0)
            b = each[rng.integers(len(each), size=(DRAWS, len(each)))].mean(1)
            rows.append(
                [
                    model,
                    src,
                    trained,
                    e,
                    *r,
                    100 * r[1] / r[0],
                    *interval(100 * b[:, 1] / b[:, 0]),
                    100 * (r[0] - r[1]) / (inside[0] + r[0]),
                    *interval(100 * (b[:, 0] - b[:, 1]) / (inside[0] + b[:, 0])),
                    100 * ends[1] / ends[0],
                    100 * np.sort(each[:, 0])[-3:].sum() / each[:, 0].sum(),
                    m.acquired,
                    m.kept,
                    m.kept_lo,
                    m.kept_hi,
                    m.bias,
                    m.bias_lo,
                    m.bias_hi,
                ]
            )
    d = pd.DataFrame(
        rows,
        columns=[
            "model",
            "src",
            "trained",
            "passes",
            "R_early",
            "R_late",
            "kept",
            "kept_lo",
            "kept_hi",
            "bias",
            "bias_lo",
            "bias_hi",
            "kept_ends",
            "top3",
            "measured_acquired",
            "measured_kept",
            "measured_kept_lo",
            "measured_kept_hi",
            "measured_bias",
            "measured_lo",
            "measured_hi",
        ],
    )
    d.to_csv(TABLES / "size_terms.csv", index=False, float_format="%.6g")
    last = d[
        (d.trained != "early")
        & (d.passes == d.groupby(["model", "src", "trained"]).passes.transform("max"))
    ].set_index(["model", "src"])
    print(last.round(2).to_string())
    clear = last.index.isin(CLEAR)
    print(
        {
            "cases": len(last),
            "share lost, clear cases": (100 - last.kept[clear]).round(1).to_dict(),
            "median": round(100 - last.kept.median(), 1),
            "rank correlation of shares": round(
                last.kept.corr(last.measured_kept, method="spearman"), 2
            ),
            "of biases": round(last.bias.corr(last.measured_bias, method="spearman"), 2),
        }
    )
    for model, v in last.groupby(level=0):
        print(
            model,
            len(v),
            "rank correlation of shares",
            round(v.kept.corr(v.measured_kept, method="spearman"), 2),
            "of biases",
            round(v.bias.corr(v.measured_bias, method="spearman"), 2),
            "median estimated and measured bias",
            round(v.bias.median(), 2),
            round(v.measured_bias.median(), 2),
        )


if __name__ == "__main__":
    main()
