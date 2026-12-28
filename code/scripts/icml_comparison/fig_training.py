"""Reproduce the effect of the training interval on paired CRPS differences."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "results/experiments/icml_comparison"
FIGURE = ROOT / "results/papers/icml_time_scale/figures/training.pdf"
SEEDS = (103, 239, 379)
SCHEMES = ("coarse", "fine")
PANELS = (("sense", "SENSE", 77, 19_964), ("uci", "Portugal", 80, 27_760))
INK, GREY = "#172733", "#465866"
DIRECT, REPEATED = "#CF6626", "#24669A"


def paired(source, series, days):
    """Keep the same evaluation cases, and give each series equal weight."""
    with np.load(DATA / "overlap" / f"{source}.npz") as f:
        j, folds = f["j"], f["fold"]
    with np.load(DATA / "overlap" / f"units_{source}_frozen.npz") as f:
        cases = f["ids"]
    assert len(cases) == days
    counts = np.bincount(j[cases])
    assert len(counts) == series and counts.min() > 0
    scores = np.zeros((len(SEEDS), len(SCHEMES), series, 3))
    for k, seed in enumerate(SEEDS):
        for i, scheme in enumerate(SCHEMES):
            ids = []
            for fold in (0, 1):
                name = f"{source}_tiny_{seed}_{fold}_0_{scheme}.npz"
                with np.load(DATA / "coupling" / name) as f:
                    case, values = f["ids"], f["loss"][:, :, 1].T
                assert values.shape == (len(case), 3) and np.isfinite(values).all()
                assert (folds[j[case]] != fold).all()
                ids.append(case)
                np.add.at(scores[k, i], j[case], values)
            np.testing.assert_array_equal(np.sort(np.concatenate(ids)), cases)
    scores /= counts[None, None, :, None]
    means = scores.mean(0)
    contrast = means[..., 0] - means[..., 1]
    switched = np.sum((contrast[0] < 0) & (contrast[1] > 0))
    print(source, "Direct, Repeated, Original after training at 90 and 30 minutes")
    print(means.mean(1).round(5), "switches", switched, "of", series)
    print("Direct minus Repeated", contrast.mean(1).round(5))
    return contrast, means.mean(1)


def verify(source, means, contrast):
    """Match independently aggregated estimates before rendering."""
    frame = pd.read_csv(DATA / "coupling" / "scale_matched_scores.csv")
    frame = frame[(frame.source == source) & (frame.block == 14)]
    ref = frame.pivot(index="scheme", columns="method", values="score")
    np.testing.assert_allclose(means, ref.loc[list(SCHEMES), ["direct", "repeated", "original"]])
    rows = pd.read_csv(DATA / "coupling" / "scale_matched_shifts.csv")
    check = rows[
        (rows.source == source)
        & (rows.block == 14)
        & (rows.reference_scheme == "coarse")
        & (rows.alternative_scheme == "fine")
    ]
    assert check.series_switch.item() == np.sum((contrast[0] < 0) & (contrast[1] > 0))
    assert check.series_opposite_switch.item() == np.sum((contrast[0] > 0) & (contrast[1] < 0))
    print("Opposite direction", check.series_opposite_switch.item())


def pack(ax, series):
    """Spread dense endpoints along the category axis. The CRPS stays fixed."""
    dx, dy = np.diff(ax.transData.transform([[0, 0], [1, 1]]), axis=0)[0] * 72 / ax.figure.dpi
    r = 2.15
    recent = np.full(len(series), -np.inf)
    positions = np.zeros(len(series))
    for i in np.argsort(series):
        y = series[i] * dy
        slot = np.flatnonzero(y - recent >= r)[0]
        recent[slot] = y
        positions[i] = ((slot + 1) // 2) * (-1 if slot % 2 else 1)
    return positions * min(r, 16.0 / max(1, abs(positions).max())) / dx


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#637681",
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "xtick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.size": 0,
            "ytick.major.pad": 3,
            "xtick.major.pad": 3,
            "axes.labelpad": 3,
            "pdf.fonttype": 42,
            "axes.axisbelow": True,
            "grid.color": "#DFE4E7",
            "grid.linewidth": 0.55,
        }
    )
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.7, 2.2))
    fig.subplots_adjust(left=0.107, right=0.985, top=0.802, bottom=0.19, wspace=0.115)
    for ax, tag, (source, label, n, days) in zip(axes, "ab", PANELS, strict=True):
        contrast, means = paired(source, n, days)
        verify(source, means, contrast)
        switches = np.sum((contrast[0] < 0) & (contrast[1] > 0))
        ax.text(
            0,
            1.09,
            f"{tag}   {label}",
            transform=ax.transAxes,
            ha="left",
            va="center",
            weight="bold",
            fontsize=9,
        )
        ax.text(
            1,
            1.09,
            f"{switches} of {n} favour a match",
            ha="right",
            va="center",
            fontsize=8,
            color=GREY,
            transform=ax.transAxes,
        )
        assert abs(contrast).max() < 50
        ax.set(
            xlim=(-0.55, 1.55),
            ylim=(-50, 50),
            xticks=[0, 1],
            xticklabels=["90 min", "30 min"],
            yticks=[-40, -20, 0, 20, 40],
        )
        ax.grid(axis="y")
        ax.axhline(0, color=GREY, lw=0.8)
        positions = np.stack([k + pack(ax, v) for k, v in enumerate(contrast)])
        ax.plot(positions, contrast, lw=0.48, alpha=0.42, color="#708491", zorder=2)
        for k, v in enumerate(contrast):
            for mask, color, marker in [(v < 0, DIRECT, "s"), (v >= 0, REPEATED, "o")]:
                ax.scatter(
                    positions[k, mask],
                    v[mask],
                    s=2.5,
                    c=color,
                    marker=marker,
                    linewidths=0,
                    zorder=3,
                )
        mean = contrast.mean(1)
        ax.plot([0, 1], mean, color=INK, marker="D", mfc="white", ms=4.5, mew=1, lw=1.35, zorder=4)
        for x, val in enumerate(mean):
            ax.annotate(
                f"{val:+.2f}".replace("-", "−"),
                (x, val),
                xytext=(21 if x else -21, 0),
                textcoords="offset points",
                va="center",
                ha="left" if x else "right",
                fontsize=8.2,
                color=INK,
                weight="bold",
            )
    axes[0].set_ylabel("CRPS difference\n(Direct − Repeated)")
    fig.text(
        0.546, 0.035, "Interval used in continued training", ha="center", va="center", fontsize=8.5
    )
    fig.legend(
        [
            Line2D([], [], color=DIRECT, ls="none", marker="s", ms=4),
            Line2D([], [], color=REPEATED, ls="none", marker="o", ms=4),
            Line2D([], [], color=INK, lw=1.2, marker="D", mfc="white", ms=4),
        ],
        ["Direct has lower CRPS", "Repeated has lower CRPS", "Mean across series"],
        loc="center",
        ncols=3,
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=2,
        borderpad=0,
    )
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, metadata={"CreationDate": None, "Creator": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
