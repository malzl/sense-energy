"""Plot the value of an update, transfer across issue times and the cost of training for more than one time."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import figure_style as fs

ROOT = Path(__file__).parent
SOURCES = ("sense", "uci")
LABELS = ("SENSE, 77 clinical sites", "Portugal, 80 customers")
ARMS = {
    "incumbent": ("16:30 only", fs.EARLY, "o"),
    "midnight": ("Midnight only", fs.MIDNIGHT, "s"),
    "native": ("Sampled windows", fs.INK, "^"),
    "uniform": ("Random time, fixed day", fs.BOLT_HISTORY, "D"),
    "aligned_incumbent": ("16:30, fixed positions", fs.BOLT_HISTORY, "D"),
    "early": ("16:00, by lead", fs.EARLY, "o"),
    "aligned_early": ("16:00, fixed positions", fs.BOLT_HISTORY, "D"),
}


def ticks(lo, hi, n=5):
    raw = (hi - lo) / n
    step = 10.0 ** np.floor(np.log10(raw))
    inc = next(k * step for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * step >= raw)
    return np.arange(np.floor(lo / inc), np.ceil(hi / inc) + 1) * inc


def style_axis(ax):
    ax.tick_params(length=2.2, pad=2)
    ax.spines[["left", "bottom"]].set_linewidth(0.55)
    ax.set_axisbelow(True)


def legend(fig, arms, y, cols):
    handles = fs.key_handles([(a, *ARMS[a]) for a in arms])
    fig.legend(
        handles=handles,
        ncol=cols,
        loc="center",
        bbox_to_anchor=(0.5, y),
        borderpad=0,
        columnspacing=1.6,
        handletextpad=0.45,
    )


def decision(metrics, out):
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.04))
    rows = [
        ("incumbent", "train", "Training records", fs.INK, "s"),
        ("incumbent", "held", "Same dates held out", fs.INK, "o"),
        ("incumbent", "later", "Later, same model", fs.BOLT_HISTORY, "D"),
        ("midnight", "new_policy", "Later, trained for midnight", fs.MIDNIGHT, "o"),
    ]
    keys = [(s, a, k) for s in SOURCES for a, k, *_ in rows]
    rng = metrics.loc[keys]
    marks = ticks(min(-1, rng.lo.min()), max(1, rng.hi.max()), 6)
    for j, src in enumerate(SOURCES):
        ax = fig.add_axes([0.235 + 0.396 * j, 0.26, 0.349, 0.578])
        fs.heading(ax, "ab"[j], LABELS[j], pad=5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set(ylim=(-0.53, 3.54), xticks=marks, xlim=(marks[0] - 0.2, marks[-1] + 0.2))
        fs.reference(ax, axis="x")
        ax.axhline(1.5, lw=0.55, color=fs.LIGHT)
        for i, (arm, metric, label, color, shape) in enumerate(rows):
            r = metrics.loc[src, arm, metric]
            val = r["mean"]
            y = 3 - i
            ax.plot([r.lo, r.hi], [y, y], color=color, lw=1.35, solid_capstyle="round")
            ax.plot(
                val,
                y,
                ms=4.8,
                marker=shape,
                color=color,
                mfc="white" if i == 1 else color,
                mec=color if i == 1 else "white",
                mew=0.7 if i == 1 else 0.4,
            )
            if not j:
                ax.text(
                    -0.04,
                    y,
                    label,
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=fs.SMALL,
                )
        style_axis(ax)
    fig.text(
        0.606,
        0.036,
        "Reduction in CRPS relative to the original 16:30 forecast (%)",
        ha="center",
    )
    fs.save(fig, out, "decision")


def transfer(curves, out):
    """One training time and a common score scale in both countries."""
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.26))
    for j, src in enumerate(SOURCES):
        ax = fig.add_axes([0.103 + 0.482 * j, 0.225, 0.387, 0.63])
        z = curves.query(
            "src==@src and arm=='incumbent' and metric=='gain' and extra>=0"
        ).sort_values("extra")
        x, y = z.extra.to_numpy(), z["mean"].to_numpy()
        np.testing.assert_array_equal(x, np.arange(16))
        fs.heading(ax, "ab"[j], LABELS[j], pad=5)
        ax.set(xlim=(-0.48, 15.48), ylim=(0, 1.15), yticks=np.arange(0, 1.01, 0.25))
        ax.set_xticks([0, 3, 7, 11, 15], ["16:30", "18:00", "20:00", "22:00", "00:00"])
        ax.grid(axis="y", color=fs.FAINT, lw=0.5)
        ax.fill_between(
            x,
            z["min"].to_numpy(),
            z["max"].to_numpy(),
            color=fs.EARLY,
            alpha=0.16,
            lw=0,
        )
        ax.plot(
            x, y, color=fs.EARLY, marker="o", mec="white", mew=0.35, ms=3.7, lw=1.38
        )
        for k, off, ha in [(0, 6, "left"), (7, -14, "center"), (15, 9, "right")]:
            ax.annotate(
                f"{y[k]:.2f}",
                (k, z["min"].iloc[k] if k == 7 else z["max"].iloc[k]),
                xytext=(0, off),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=fs.LABEL,
            )
        if not j:
            ax.set_ylabel("Training gain (scaled CRPS)", labelpad=3)
        style_axis(ax)
    fig.text(0.534, 0.035, "Issue time after training for 16:30", ha="center")
    fs.save(fig, out, "transfer")


def exposure(data, out):
    from grid_view import MODELS

    z = data.query("first=='early'").copy()
    assert z.groupby("model").size().eq(4).all()
    z[["gap_first", "gap_second"]] = z[["gap_first", "gap_second"]].abs()
    med = z.groupby("model").median(numeric_only=True).loc[list(MODELS)]
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.50))
    colors = [fs.EARLY, fs.BOLT_HISTORY]
    handles = fs.key_handles(
        [
            ("fixed", "16:30 only", colors[0], "o"),
            ("both", "Half at 16:30, half at midnight", colors[1], "D"),
        ]
    )
    fig.legend(
        handles=handles,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.5, 0.949),
        borderpad=0,
        handletextpad=0.45,
    )
    for j, (key, title) in enumerate(
        [("gap", "Absolute gap"), ("gain", "Mean training gain")]
    ):
        ax = fig.add_axes([0.206 + 0.423 * j, 0.227, 0.345, 0.555])
        fs.heading(ax, "ab"[j], title, pad=4)
        ax.set(ylim=(6.55, -0.55), xlim=(-0.42, 30) if not j else (0, 0.90))
        ax.set_yticks(range(7), list(MODELS.values()) if not j else [""] * 7)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30] if not j else [0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("Percentage points" if not j else "Scaled CRPS", labelpad=3)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", lw=0.52, color=fs.FAINT)
        for k, (model, r) in enumerate(med.iterrows()):
            xx = [r[key + "_first"], r[key + "_second"]]
            yy = [k - 0.085, k + 0.085]
            ax.plot(xx, yy, color=fs.GREY, lw=0.82)
            for x, y, color, m in zip(xx, yy, colors, ["o", "D"], strict=True):
                ax.plot(
                    x,
                    y,
                    marker=m,
                    color=color,
                    mec="white",
                    mew=0.44,
                    ms=4.8,
                    clip_on=False,
                )
        style_axis(ax)
        ax.tick_params(axis="y", length=0)
    fs.save(fig, out, "exposure")


def recipes(metrics, out):
    arms = ["incumbent", "native", "uniform", "midnight"]
    fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.50))
    legend(fig, arms, 0.951, 4)
    d = []
    for src in SOURCES:
        for a in arms:
            d.append((metrics.loc[src, a, "early_cost"], metrics.loc[src, a, "gap"]))
    xm = ticks(min(0, min(r.lo for r, _ in d)), max(0, max(r.hi for r, _ in d)))
    ym = ticks(min(0, min(r.lo for _, r in d)), max(0, max(r.hi for _, r in d)))
    for j, src in enumerate(SOURCES):
        ax = fig.add_axes([0.108 + j * 0.486, 0.213, 0.385, 0.563])
        fs.heading(ax, "ab"[j], LABELS[j], pad=5)
        ax.set(
            xticks=xm,
            yticks=ym,
            xlim=(xm[0] - 0.15, xm[-1] + 0.15),
            ylim=(ym[0] - 0.15, ym[-1] + 0.15),
        )
        fs.reference(ax, axis="x")
        fs.reference(ax, axis="y")
        if not j:
            ax.set_ylabel("Gap in estimated benefit\n(percentage points)")
        for a in arms:
            _, c, m = ARMS[a]
            x, y = metrics.loc[src, a, "early_cost"], metrics.loc[src, a, "gap"]
            ax.plot([x.lo, x.hi], [y["mean"]] * 2, lw=1.15, color=c)
            ax.plot([x["mean"]] * 2, [y.lo, y.hi], lw=1.15, color=c)
            ax.plot(x["mean"], y["mean"], marker=m, ms=5, color=c, mec="white", mew=0.5)
        style_axis(ax)
    fig.text(0.545, 0.025, "Change in CRPS at 16:30 on later dates (%)", ha="center")
    fs.save(fig, out, "recipes")


def plot(tables, out):
    out.mkdir(exist_ok=True, parents=True)
    m = pd.read_csv(tables / "transfer_metrics.csv").set_index(
        ["src", "arm", "metric"], verify_integrity=True
    )
    c = pd.read_csv(tables / "transfer_curves.csv")
    exposure(pd.read_csv(tables / "exposure.csv"), out)
    joint = pd.read_csv(tables / "repetitions.csv").set_index(["src", "metric"])
    # The operating comparisons use the same repetition and cluster draws.
    draws = m.copy()
    for arm, k, measure in [
        ("incumbent", "train", "train"),
        ("incumbent", "held", "held"),
        ("incumbent", "later", "update"),
        ("midnight", "new_policy", "dedicated"),
    ]:
        for src in SOURCES:
            r = joint.loc[src, measure]
            np.testing.assert_allclose(
                r.estimate, m.loc[(src, arm, k), "mean"], atol=2e-7
            )
            draws.loc[(src, arm, k), ["lo", "hi"]] = [r.joint_lo, r.joint_hi]
    decision(draws, out)
    transfer(c, out)
    recipes(m, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=ROOT / "tables")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("AUDIT_FIGURES", ROOT / "figures")),
    )
    args = ap.parse_args()
    plot(args.tables, args.out)
