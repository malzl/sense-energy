"""Figures obtained from aggregate tables, with no example trajectories."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sense_revisions_mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from verify_results import TRIALS, WHERE, verify

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "paper/figures"
BLUE = "#11628d"
RED = "#bb481d"
INK = "#142937"
GREY = "#5d737e"
LINE = "#ccdade"
PALE = "#e8f0f3"
TEAL = "#007565"
LABELS = {"sense": "Clinical sites", "uci": "Public electricity meters", "noaa": "Weather stations"}
SIZES = {"sense": "SENSE", "uci": "UCI", "noaa": "NOAA"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.1,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "axes.labelcolor": INK,
        "font.weight": "normal",
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(fig, title):
    FOLDER.mkdir(parents=True, exist_ok=True)
    fig.savefig(FOLDER / (title + ".pdf"), metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)


def show_design():
    fig, ax = plt.subplots(figsize=(6.75, 1.98))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    for x, label in [
        (1, "Forecast issued"),
        (22, "Earlier readings"),
        (46, "15 new readings"),
        (73, "Same 48 targets"),
    ]:
        ax.text(x, 27, label, weight="bold", va="center", ha="left")
    for y, name, col, off in [(18, "16:30", BLUE, 15), (10.2, "Midnight", RED, 0)]:
        ax.text(1, y + 2.6, name, weight="bold", color=col, va="center")
        ax.add_patch(Rectangle((21, y), 24, 5.2, facecolor=PALE, edgecolor="none"))
        ax.text(33, y + 2.6, "336 inputs", ha="center", va="center")
        ax.add_patch(
            Rectangle(
                (46, y),
                20,
                5.2,
                facecolor="white" if off else "#f7e3d8",
                edgecolor=LINE if off else "none",
                linewidth=0.75,
            )
        )
        ax.text(
            56,
            y + 2.6,
            "Unavailable" if off else "Observed",
            ha="center",
            va="center",
            color=GREY if off else INK,
        )
        ax.add_patch(Rectangle((67, y), 32, 5.2, facecolor=col, edgecolor="none"))
        ax.text(
            83,
            y + 2.6,
            f"Leads {off + 1} to {off + 48}",
            ha="center",
            va="center",
            color="white",
            weight="bold",
        )
    ax.plot([0.7, 99], [7.8, 7.8], color=LINE, linewidth=0.7)
    ax.text(1, 4.1, "Training example", weight="bold", va="center")
    ax.text(21, 4.1, "The target day or a day two weeks earlier, at either issue time", va="center")
    save(fig, "design")


def contrasts():
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.52), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.749, bottom=0.21, wspace=0.12)
    labs = [
        ("prior_early", "Control, early", GREY, "D"),
        ("exact_early", "Exposed, early", BLUE, "o"),
        ("prior_late", "Control, late", "#809764", "^"),
        ("exact_late", "Exposed, late", RED, "s"),
    ]
    for j, (ax, (key, title)) in enumerate(zip(axes, LABELS.items(), strict=True)):
        d = pd.read_csv(TRIALS / (key + "_contrast.csv"), dtype={"seed": str})
        d = d[(d.metric == "crps_revision_pct") & (d.seed == "mean")]
        ax.axhline(0, color=GREY, lw=0.75, zorder=1)
        ax.grid(axis="y", color=PALE, lw=0.75)
        for k, (arm, text, col, mark) in enumerate(labs):
            a = d[d.contrast == arm].set_index("dose").loc[[1, 4, 16]]
            x = np.arange(len(a)) + 0.16 * (k - 1.5)
            lo, hi = a.estimate - a.low, a.high - a.estimate
            ax.errorbar(
                x,
                a.estimate,
                yerr=[lo, hi],
                fmt=mark,
                ms=4.2,
                color=col,
                elinewidth=1.15,
                capsize=2.2,
                markeredgewidth=0.8,
                label=text,
                zorder=4,
            )
        ax.set_xlim(-0.48, 2.48)
        ax.set_xticks([0, 1, 2], ["1", "4", "16"])
        ax.set_title(f"{'abc'[j]}   {title}", loc="left", pad=6, fontsize=8.4)
    axes[0].set_ylabel("CRPS reduction (%)")
    fig.supxlabel("Presentations of each training example", fontsize=8, y=0.032)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.013),
        ncol=4,
        fontsize=7.1,
        handletextpad=0.16,
        columnspacing=0.75,
    )
    save(fig, "revision")


def crop():
    """Signed change in revision and absolute change before averaging."""
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.15), sharex=True)
    fig.subplots_adjust(top=0.742, bottom=0.245, left=0.232, right=0.98, wspace=0.12)
    for k, (ax, src) in enumerate(zip(axes, ["sense", "uci"], strict=True)):
        frame = pd.read_csv(WHERE / f"crop_contrasts_{src}.csv")
        a = frame[(frame.metric == "crps") & (frame.dose == 16)]
        ax.set_title(("a   " if not k else "b   ") + LABELS[src], loc="left", fontsize=8.7)
        ax.axvline(0, color=GREY, lw=0.8)
        ax.grid(axis="x", color=PALE, lw=0.7)
        for h, ct in enumerate(["D", "abs_D"]):
            d = a[a.contrast == ct].set_index("schedule").loc[["fixed", "random", "rotation"]]
            ax.errorbar(
                100 * d.estimate,
                np.array([2, 1, 0]) + 0.13 * (1 - 2 * h),
                xerr=[100 * (d.estimate - d.low), 100 * (d.high - d.estimate)],
                color=[BLUE, RED][h],
                fmt=["o", "s"][h],
                ms=4,
                capsize=2.2,
                lw=1.05,
                label=["Mean difference", "Mean absolute difference"][h],
            )
        ax.set_yticks(
            [2, 1, 0],
            ["Always at 16:30", "One random time", "All 16 times"] if not k else ["", "", ""],
        )
        ax.set_ylim(-0.49, 2.52)
    fig.supxlabel("Change in the revision gain (CRPS points)", y=0.012, x=0.60, fontsize=7.8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.56, 1.023),
        ncol=2,
        handletextpad=0.22,
        fontsize=7.6,
    )
    save(fig, "schedule")


def delayed():
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.44), sharex=True)
    fig.subplots_adjust(left=0.235, right=0.98, top=0.747, bottom=0.23, wspace=0.09)
    labels = ["Control, early", "Exposed, early", "Control, late", "Exposed, late"]
    for k, (ax, source) in enumerate(zip(axes, ["sense", "uci"], strict=True)):
        d = pd.read_csv(WHERE / f"withheld_{source}_103_0.0001.csv")
        d = (
            d[d.dose == 16]
            .set_index("arm")
            .loc[["prior_early", "exact_early", "prior_late", "exact_late"]]
        )
        ax.axvline(0, color=GREY, lw=0.75)
        ax.axhline(1.5, color=LINE, lw=0.65)
        for i, (metric, label, colour, marker) in enumerate(
            [
                ("timing", "Move to midnight", BLUE, "o"),
                ("reveal", "Reveal 15 readings", RED, "s"),
                ("total", "Overall change", GREY, "D"),
            ]
        ):
            v = d[metric].to_numpy() * 100
            ax.errorbar(
                v,
                np.arange(3, -1, -1) + 0.22 * (1 - i),
                xerr=[v - 100 * d[metric + "_low"], 100 * d[metric + "_high"] - v],
                color=colour,
                fmt=marker,
                ms=3.7,
                capsize=1.8,
                lw=1.0,
                label=label,
            )
        ax.set_title(("a   " if not k else "b   ") + LABELS[source], loc="left", fontsize=8.7)
        ax.set_yticks([3, 2, 1, 0], labels if not k else [""] * 4)
        ax.set_ylim(-0.49, 3.49)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.grid(axis="x", color=PALE, lw=0.65)
    fig.supxlabel("CRPS reduction (points)", y=0.02, x=0.60, fontsize=8.0)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.54, 1.025),
        frameon=False,
        handletextpad=0.2,
        fontsize=7.6,
    )
    save(fig, "delayed")


def adapt():
    """Each point is a complete, paired contrast. The three seeds vary both assignment and order."""
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.01), sharey=True)
    fig.subplots_adjust(left=0.098, right=0.985, top=0.69, bottom=0.233, wspace=0.10)
    for k, (ax, source) in enumerate(zip(axes, ["sense", "uci"], strict=True)):
        b = pd.read_csv(WHERE / "model_selection" / f"{source}.csv")
        c = pd.read_csv(WHERE / f"chronos3_{source}.csv")
        assert b.cases.unique().tolist() == c.cases.unique().tolist()
        assert b.series.unique().tolist() == c.series.unique().tolist()
        ax.axhline(0, color=GREY, lw=0.75)
        ax.grid(axis="y", color=PALE, lw=0.8)
        for pos, (m, label, col, mk) in enumerate(
            [
                ("full", "Bolt, all parameters", BLUE, "o"),
                ("head", "Bolt, output block", RED, "s"),
                ("base", "Chronos-3 Base", TEAL, "D"),
            ]
        ):
            if m == "base":
                t = c[(c.task == "steps") & (c.stat == "C")].pivot(
                    index="dose", columns="seed", values="estimate"
                )
            else:
                r = b[(b.method == m) & (b.arm == "interaction")].pivot(
                    index=["dose", "seed"], columns="origin", values="mean"
                )
                # model_comparison uses the reduction in CRPS, so invert the interaction.
                t = (r.late - r.early).unstack("seed")
            y = t.loc[[1, 4, 16], ["137", "269", "521"]].to_numpy() * 100
            np.testing.assert_allclose(t.loc[[1, 4, 16], "mean"] * 100, y.mean(1), atol=1e-6)
            x = np.arange(3) + 0.215 * (pos - 1)
            ax.vlines(x, y.min(1), y.max(1), color=col, lw=1.1, zorder=2)
            ax.scatter(
                x, y.mean(1), s=16, color=col, marker=mk, label=label, zorder=3, linewidths=0.5
            )
        ax.set_xticks(range(3), ["1", "4", "16"])
        ax.set_xlim(-0.48, 2.48)
        ax.set_title(("a   " if not k else "b   ") + LABELS[source], loc="left", fontsize=8.5)
    np.atleast_1d(axes)[0].set_ylabel("Interaction (points)", fontsize=8)
    fig.supxlabel("Presentations of each training example", fontsize=8, y=0.016)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=7.6,
        handletextpad=0.15,
        bbox_to_anchor=(0.54, 1.025),
        columnspacing=1.2,
    )
    save(fig, "adaptation")


if __name__ == "__main__":
    verify()
    show_design()
    contrasts()
    crop()
    delayed()
    adapt()
