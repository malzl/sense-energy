"""Compare CRPS on training dates and the same dates held out at four forecast origins."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from timing_design import TIMES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_style as fs  # noqa: E402

DARK = "#152D3F"
MODES = [("issue_lead", "Positions vary"), ("target_clock", "Positions fixed")]
WIDE_HEADINGS = {"issue_lead": "Relative to forecast origin", "target_clock": "Relative to midnight"}
PANELS = [("sense", "SENSE"), ("uci", "Portugal")]
PDF_META = {"Creator": "Matplotlib", "CreationDate": None, "ModDate": None}
# One sequential, single-hue scale from 0 to 4 scaled CRPS points, monotone in grey.
COLORS = LinearSegmentedColormap.from_list(
    "ink_blue", ["#F4F6F8", "#D2DCE5", "#9CB2C5", "#5D7E9B", "#25445F"]
)


def means(b):
    """Compare the four training origins with the twelve other cells before rounding."""
    assert b.shape == (4, 4) and b.min() >= 0 and b.max() <= 4
    return b.diagonal().mean(), b[~np.eye(4, dtype=bool)].mean()


def cell_color(value):
    """Choose black or white text by contrast with the cell background."""
    rgb = np.asarray(COLORS(value / 4)[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    return "white" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else fs.INK


def matrix(table, k):
    return (
        table.pivot(index="assigned", columns="evaluated", values=k)
        .loc[list(TIMES), list(TIMES)]
        .to_numpy()
    )


def calculate(data):
    out = []
    for (s, m, e), g in data.groupby(["source", "mode", "epoch"]):
        b = matrix(g, "benefit")
        a = matrix(g, "used")
        c = matrix(g, "withheld")
        np.testing.assert_allclose(c - a, b)
        diag = np.diag(b).mean()
        rem = b[~np.eye(4, dtype=bool)].mean()

        def delta(q):
            return 100 * (1 - q[-1] / q[0])

        def spread(x):
            return np.ptp(x[:, :, None] - x[:, None, :], axis=0).max()

        # The largest change in a relative advantage across all possible
        # row weightings occurs at two vertices of the simplex.
        for share in [0.25, 0.7, 1.0]:
            w = np.r_[share, np.repeat((1 - share) / 3, 3)]
            seen, withheld = w @ a, w @ c
            out.append(
                dict(
                    source=s,
                    mode=m,
                    epoch=e,
                    weight_1630=share,
                    assigned=diag,
                    others=rem,
                    difference=diag - rem,
                    largest_margin_change=spread(b),
                    used_gain=delta(seen),
                    withheld_gain=delta(withheld),
                    understatement=delta(withheld) - delta(seen),
                    used_best=TIMES[seen.argmin()],
                    withheld_best=TIMES[withheld.argmin()],
                )
            )
    return out


def plot(data, folder):
    df = data[data.epoch == 16]
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "axes.labelcolor": DARK,
            "axes.titlecolor": DARK,
            "ytick.color": DARK,
            "xtick.color": DARK,
            "text.color": DARK,
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(8.5, 5.9))
    fig.subplots_adjust(left=0.147, right=0.865, top=0.866, bottom=0.17, hspace=0.42, wspace=0.31)
    for i, (src, region) in enumerate(PANELS):
        for j, (mode, title) in enumerate(MODES):
            a = ax[i, j]
            b = matrix(df[(df.source == src) & (df["mode"] == mode)], "benefit")
            trained, others = means(b)
            im = a.imshow(b, aspect="auto", vmin=0, vmax=4, cmap=COLORS)
            for x, y in np.ndindex(4, 4):
                a.text(
                    x,
                    y,
                    f"{b[y, x]:.1f}",
                    ha="center",
                    va="center",
                    color=cell_color(b[y, x]),
                    fontsize=10,
                    weight="bold" if x == y else "normal",
                )
            for k in [0.5, 1.5, 2.5]:
                a.axvline(k, color="white", lw=1.5)
                a.axhline(k, color="white", lw=1.5)
            for spine in a.spines.values():
                spine.set_visible(False)
            a.set_xticks(range(4), TIMES)
            a.set_yticks(range(4), TIMES)
            a.tick_params(axis="both", length=0, pad=6)
            a.set_title(
                chr(97 + i * 2 + j) + "   " + region,
                loc="left",
                pad=6,
                fontsize=10.4,
                fontweight="bold",
            )
            a.text(0.5, -0.22, f"Trained time  {trained:.2f}      Other times  {others:.2f}",
                   transform=a.transAxes, ha="center", va="center", fontsize=9.4)
            if i == 0:
                a.text(
                    0.5,
                    1.26,
                    title,
                    fontsize=12,
                    weight="bold",
                    transform=a.transAxes,
                    ha="center",
                )
    fig.text(
        0.017,
        0.512,
        "Forecast origin assigned during training",
        ha="center",
        va="center",
        rotation=90,
        fontsize=10,
    )
    fig.text(0.50, 0.055, "Forecast origin at evaluation", ha="center", fontsize=10)
    c = fig.colorbar(im, cax=fig.add_axes([0.895, 0.17, 0.018, 0.696]), ticks=[0, 1, 2, 3, 4])
    c.outline.set_visible(False)
    c.ax.tick_params(length=2, color=DARK)
    c.set_label("Decrease in scaled CRPS on training dates", labelpad=9, fontsize=9.4)
    fig.savefig(folder / "issue_times.pdf", dpi=180, facecolor="white", metadata=PDF_META)
    plt.close(fig)


def plot_wide(data, folder):
    """Figure 5. Four matrices on one colour scale at the printed width; the 16:30 training row of the two
    SENSE matrices is outlined. The means below each matrix are of the four diagonal and twelve other cells."""
    df = data[data.epoch == 16]
    with plt.rc_context(fs.STYLE):
        width, height = fs.TEXT_WIDTH, 2.15
        f = plt.figure(figsize=(width, height))
        left, wm, inner, outer = 0.118, 0.195, 0.022, 0.05
        bottom, top = 0.375, 0.825
        lefts = [left, left + wm + inner, left + 2 * wm + inner + outer, left + 3 * wm + 2 * inner + outer]
        for group, (src, region) in enumerate(PANELS):
            x0, x1 = lefts[2 * group], lefts[2 * group + 1] + wm
            f.text((x0 + x1) / 2, 0.965, region, ha="center", va="center", size=fs.LABEL)
            f.add_artist(plt.Line2D([x0, x1], [0.925, 0.925], lw=0.6, color=fs.INK, transform=f.transFigure))
            for col, (mode, _) in enumerate(MODES):
                k = group * 2 + col
                xa = lefts[k]
                a = f.add_axes([xa, bottom, wm, top - bottom])
                f.text(xa, 0.872, "abcd"[k], weight="bold", size=fs.LABEL, ha="left", va="center")
                f.text(xa + 0.022, 0.872, WIDE_HEADINGS[mode], size=fs.LABEL, ha="left", va="center")
                b = matrix(df[(df.source == src) & (df["mode"] == mode)], "benefit")
                trained, others = means(b)
                a.imshow(b, aspect="auto", vmin=0, vmax=4, cmap=COLORS)
                for x, y in np.ndindex(4, 4):
                    v = b[y, x]
                    a.text(x, y, f"{v:.1f}", ha="center", va="center", color=cell_color(v), fontsize=fs.SMALL)
                for edge in [0.5, 1.5, 2.5]:
                    a.axvline(edge, color="white", lw=0.8)
                    a.axhline(edge, color="white", lw=0.8)
                if src == "sense":
                    assert TIMES[0] == "16:30"
                    a.add_patch(Rectangle((-0.5, -0.5), 4, 1, fill=False, ec=fs.INK, lw=0.9, clip_on=False, zorder=5))
                for spine in a.spines.values():
                    spine.set_visible(False)
                a.set_xticks(range(4), TIMES, fontsize=fs.SMALL)
                a.set_yticks(range(4), TIMES if k == 0 else [""] * 4, fontsize=fs.SMALL)
                a.tick_params(axis="both", length=0, pad=2.5)
                f.add_artist(plt.Line2D([xa, xa + wm], [0.19, 0.19], lw=0.5, color=fs.LIGHT, transform=f.transFigure))
                for y, desc, value in [(0.125, "training origin", trained), (0.05, "other origins", others)]:
                    if k == 0:
                        f.text(left - 0.008, y, desc, ha="right", va="center", size=fs.SMALL)
                    f.text(xa + wm / 2, y, f"{value:.2f}", ha="center", va="center", size=fs.SMALL)
        f.text(0.016, (bottom + top) / 2, "Forecast origin in training", rotation=90, ha="center", va="center",
               size=fs.LABEL)
        f.text((lefts[0] + lefts[3] + wm) / 2, 0.245, "Forecast origin at evaluation", ha="center", va="center",
               size=fs.LABEL)
        f.savefig(folder / "issue_times_wide.pdf", metadata=PDF_META)
        plt.close(f)
