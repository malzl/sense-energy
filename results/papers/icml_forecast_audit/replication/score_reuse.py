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


SCHEDULES = {"default": "autogluon", "selected": "early_stopping"}


def schedules(tables=TABLES):
    """Table 2, one point per training procedure and dataset.

    The selected epoch differs by fold. The matching epoch 16 rows are controls.
    """
    sources = []
    for src in ("sense", "uci"):
        for mode, setting in [("default", "default"), ("stop", "selected")]:
            raw = pd.read_csv(tables / f"bolt_{src}_{mode}_scores.csv")
            row = raw.loc[raw.setting == setting].copy()
            assert len(row) == 1 and row.data.item() == src
            row["comparison"] = SCHEDULES[setting]
            row["passes_or_updates"] = 1000 if setting == "default" else np.nan
            sources.append(row)
    return pd.concat(sources, ignore_index=True).rename(
        columns={"train_a": "train1", "train_b": "train2", "held_a": "held1", "held_b": "held2"}
    )


def verify(d, tables=TABLES):
    g = pd.read_csv(tables / "gap_comparison.csv").query("share == 70")
    lr = pd.read_csv(tables / "lora.csv").assign(comparison="lora", epoch=1000)
    extra = schedules(tables)
    k = ["data", "comparison", "passes_or_updates"]
    means = ["train1", "train2", "held1", "held2"]
    plotted = d[d.comparison.isin(SCHEDULES.values())]
    pd.testing.assert_frame_equal(
        plotted[k + means].sort_values(k).reset_index(drop=True),
        extra[k + means].sort_values(k).reset_index(drop=True),
    )
    ref = pd.concat([g, lr], ignore_index=True).rename(columns={"epoch": "passes_or_updates"})
    ref = pd.concat(
        [ref[k + ["reused", "withheld"]], extra[k + ["reused", "withheld"]]], ignore_index=True
    )
    chk = d.merge(ref, on=k, validate="one_to_one")
    assert len(chk) == len(d) == len(ref) == 46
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
            new,
            saved[(saved.data == "uci") & saved.comparison.isin(MODELS)].reset_index(drop=True),
            check_dtype=False,
            atol=1e-6,
            rtol=1e-6,
        )
    if args.csv:
        d.to_csv(args.csv, index=False)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def plot():
    """Figure 9. Both datasets share both axes; colours and shapes follow Figure 4. No fitted line or band."""
    import figure_style as fs
    from figure_style import (
        BOLT_TIME,
        KEY,
        LABEL,
        LORA_KEY,
        PASS_SIZES,
        SMALL,
        WIDTHS,
        heading,
        plt,
    )
    from visuals import FIG

    d = measures(pd.read_csv(TABLES / "score_reuse.csv"))
    verify(d)
    assert d.groupby("data").size().to_dict() == {"sense": 23, "uci": 23}
    fig = plt.figure(figsize=(WIDTHS["score_reuse"], 2.98), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    for k, (ax, src, name) in enumerate(
        zip(axes, ["sense", "uci"], ["SENSE", "Portugal"], strict=True)
    ):
        heading(ax, "ab"[k], name)
        ax.set(xlim=(-0.5, 33.5), ylim=(-1.1, 13.4), xticks=range(0, 31, 5), yticks=range(0, 13, 3))
        fs.zero(ax, "y")
        for group, _label, c, marker in KEY:
            pts = d[(d.data == src) & (d.comparison == group)].sort_values("passes_or_updates")
            assert len(pts) == 5
            ax.plot(pts.reduction, pts.gap, color=c, lw=0.8, alpha=0.8, zorder=2)
            ax.scatter(
                pts.reduction,
                pts.gap,
                s=PASS_SIZES,
                marker=marker,
                c=c,
                edgecolors="none",
                alpha=[0.45, 0.55, 0.7, 0.85, 1.0],
                zorder=3,
            )
        # Low-rank adaptation lies near the origin: drawn last, larger, in ink.
        group, _label, c, marker = LORA_KEY
        pts = d[(d.data == src) & (d.comparison == group)]
        ax.scatter(pts.reduction, pts.gap, s=40, marker=marker, c=c, edgecolors="none", zorder=6)
        # Direct labels distinguish the two schedules from the original five checkpoints.
        for group, label, marker, xytext in [
            ("autogluon", "AutoGluon", "o", (0.45, 6.5 + 2.0 * k)),
            ("early_stopping", "Early stopping", "v", (15.2, 1.15 + 0.4 * k)),
        ]:
            point = d[(d.data == src) & (d.comparison == group)].iloc[0]
            xy = (point.reduction, point.gap)
            ax.scatter(
                *xy,
                s=18,
                marker=marker,
                facecolors="white",
                edgecolors=BOLT_TIME,
                linewidths=0.95,
                zorder=7,
            )
            ax.annotate(
                label,
                xy,
                xytext=xytext,
                fontsize=SMALL,
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="-", lw=0.58, color=fs.GREY, shrinkA=1.5, shrinkB=2.8),
                zorder=1.5,
            )
        if k == 0:
            ax.set_ylabel("Gap (percentage points)")
    fig.get_layout_engine().set(rect=(0, 0.20, 1, 0.80))
    fig.text(
        0.5,
        0.159,
        "Reduction in mean CRPS on training dates relative to the same dates held out (%)",
        ha="center",
        va="center",
        fontsize=LABEL,
    )
    fig.legend(
        handles=fs.key_handles(KEY + [LORA_KEY]),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
    )
    fs.save(fig, FIG, "score_reuse")
