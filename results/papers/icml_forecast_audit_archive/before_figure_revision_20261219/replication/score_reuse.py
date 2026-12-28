"""Reproduce the 70% comparisons from stored fivefold scores, without fitting models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
MODELS = ["bolt_time", "bolt_history", "c2_rate6", "c2_rate5", "lora"]


def from_folds(src, scores, lora):
    rows = []
    for model in MODELS:
        first = 6101 if model == "bolt_history" else 840
        names = {
            "bolt_time": "grid_" + src + "_tiny_{}_70.npz",
            "bolt_history": "study_" + src + "_history_{}_70.npz",
            "c2_rate6": "modern_" + src + "_{}_70_6.npz",
            "c2_rate5": "modern_" + src + "_{}_70_5.npz",
            "lora": src + "_{}.npz",
        }
        folder = lora if model == "lora" else scores
        runs = []
        for seed in range(first, first + 5):
            with np.load(folder / names[model].format(seed), allow_pickle=False) as file:
                run = {
                    k: file[k]
                    for k in file.files
                    if k in ["train", "day", "site", "cr"] or k.startswith("cr_")
                }
            if runs:
                for k in ["day", "site"]:
                    np.testing.assert_array_equal(run[k], runs[0][k])
            runs.append(run)
        mask = np.stack([r["train"] for r in runs])
        assert mask.dtype == bool and (mask.sum(0) == 4).all()
        for step in [1000] if model == "lora" else [1, 2, 4, 8, 16]:
            key = "cr" if model == "lora" else f"cr_{step}"
            scores5 = np.stack([r[key] for r in runs]).astype(float)
            assert scores5.shape == (*mask.shape, 2, 2)
            # Each pair occurs in four training folds and one held out fold.
            tr = scores5[mask].reshape(-1, 2).mean(0)
            ho = scores5[~mask].reshape(-1, 2).mean(0)
            rows.append([src, model, step, *tr, *ho])
    return pd.DataFrame(
        rows,
        columns=["data", "comparison", "passes_or_updates", "train1", "train2", "held1", "held2"],
    )


def measures(d):
    x = 100 * (1 - (d.train1 + d.train2) / (d.held1 + d.held2))
    y = 100 * (d.train2 / d.train1 - d.held2 / d.held1)
    return d.assign(reduction=x, gap=y)


def verify(d, tables=TABLES):
    g = pd.read_csv(tables / "gap_comparison.csv").query("share == 70")
    lr = pd.read_csv(tables / "lora.csv").assign(comparison="lora", epoch=1000)
    ref = pd.concat([g, lr], ignore_index=True)
    ref = ref.rename(columns={"epoch": "passes_or_updates"})
    k = ["data", "comparison", "passes_or_updates"]
    chk = d.merge(ref, on=k, validate="one_to_one")
    assert len(chk) == len(d)
    np.testing.assert_allclose(100 * (1 - chk.train2 / chk.train1), chk.reused, atol=1e-6)
    np.testing.assert_allclose(100 * (1 - chk.held2 / chk.held1), chk.withheld, atol=1e-6)
    np.testing.assert_allclose(chk.gap, chk.withheld - chk.reused, atol=1e-6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path)
    p.add_argument("--lora", type=Path)
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    saved = pd.read_csv(TABLES / "score_reuse.csv")
    d = measures(saved)
    verify(d)
    if args.scores:
        new = from_folds("uci", args.scores, args.lora or args.scores / "issue_lora")
        pd.testing.assert_frame_equal(
            new, saved[saved.data == "uci"].reset_index(drop=True), atol=1e-6, rtol=1e-6
        )
    if args.csv:
        d.to_csv(args.csv, index=False)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def plot():
    """The two datasets share both axes. Shapes and colours follow Figure 3."""
    from matplotlib.lines import Line2D
    from visuals import blue, green, lav, navy, plt, rust, save, title

    d = measures(pd.read_csv(TABLES / "score_reuse.csv"))
    verify(d)
    styles = [
        ("bolt_time", "Chronos-Bolt Tiny   Issue time", blue, "o"),
        ("bolt_history", "Chronos-Bolt Tiny   History length", green, "s"),
        ("c2_rate6", r"Chronos-2   Issue time, $10^{-6}$", lav, "D"),
        ("c2_rate5", r"Chronos-2   Issue time, $10^{-5}$", rust, "^"),
        ("lora", "Chronos-2   Low-rank adaptation", navy, "P"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.66), sharey=True)
    fig.subplots_adjust(left=0.077, right=0.987, top=0.892, bottom=0.352, wspace=0.12)
    for k, (ax, src, heading) in enumerate(
        zip(axes, ["sense", "uci"], ["a   SENSE", "b   Portugal"], strict=True)
    ):
        title(ax, heading)
        ax.set(xlim=(-0.5, 33.5), ylim=(-1.1, 13.4), xticks=range(0, 31, 5), yticks=range(0, 13, 3))
        ax.set_axisbelow(True)
        ax.grid(lw=0.42, color="#e2e8ec")
        ax.axhline(0, color="#b1c2cb", lw=0.65, zorder=0.8)
        if k == 0:
            ax.set_ylabel("Gap (percentage points)", fontsize=8)
        for group, _label, c, marker in styles:
            pts = d[(d.data == src) & (d.comparison == group)].sort_values("passes_or_updates")
            size = [42] if group == "lora" else [12, 16, 20, 26, 34]
            ax.plot(pts.reduction, pts.gap, color=c, lw=0.9, zorder=2, alpha=0.7)
            ax.scatter(
                pts.reduction,
                pts.gap,
                s=size,
                marker=marker,
                c=c,
                edgecolor="white",
                lw=0.43,
                zorder=3,
            )
    fig.text(
        0.53,
        0.201,
        "Reduction in mean CRPS on training dates relative to the same dates held out (%)",
        ha="center",
        fontsize=8,
    )
    handles = [
        Line2D([], [], marker=m, ms=5.5, mec="white", mew=0.4, lw=0, color=c, label=label)
        for _, label, c, m in styles
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        handletextpad=0.1,
        columnspacing=1.1,
        bbox_to_anchor=(0.515, -0.018),
        frameon=False,
        fontsize=7.25,
    )
    save(fig, "score_reuse")
