"""Fig. 1e. Forecast scoring and the two uses of a four-hour window.

Both the distribution and the daily profiles are schematic. Profile three
has a grid import peak during discharge, followed by a slightly lower
evening peak. With constant heat-pump efficiency and ample heat demand,
withdrawals reduce import by 10% for four hours. Recharge from noon to
midnight more than closes the gap between the two peaks.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "results/papers/clinical_forecasting/focused/figure_code"))
import _framework as F  # noqa: E402
from _framework import N  # noqa: E402

H = (np.arange(48) + 0.5) / 2
W = (H >= 8) & (H < 12)
BLUE = N.ROLE["foundation"]


def score(fig, ax):
    """Retain the original distribution-function schematic."""
    g = F.axes_mm(fig, x=10, y=40.5, w=27, h=14.5)
    N.style_axis(g)
    z = np.linspace(0, 1, 400)
    cdf = 1 / (1 + np.exp(-(z - 0.45) / 0.07))
    y_obs = 0.68
    step = (z >= y_obs).astype(float)
    g.fill_between(z, cdf, step, color=F.tint(BLUE, 0.3), lw=0, zorder=1)
    g.plot(z, cdf, color=BLUE, lw=N.LW["secondary"], zorder=2)
    g.plot(z, step, color=N.OBSERVED, lw=N.LW["secondary"], zorder=3)
    g.set_xlim(0, 1)
    g.set_ylim(0, 1.05)
    g.set_xticks([])
    g.set_yticks([0, 1])
    g.set_xlabel("Import (kWh)", labelpad=2)
    g.set_ylabel("Probability", labelpad=1)
    F.text(g, 0.30, 0.80, "$F$", ha="right", va="center", color=BLUE)
    F.text(g, y_obs + 0.03, 0.12, "$y$", ha="left", va="center")
    F.text(
        ax,
        23.5,
        57.6,
        r"$\mathrm{CRPS}=\int[F(z)-1\{y\leq z\}]^2\,\mathrm{d}z$",
        ha="center",
        va="center",
    )
    lines = [
        "Express each site’s mean CRPS",
        "as a percentage of its mean import",
        "during estimation. Average these",
        "percentages across sites.",
    ]
    for k, s in enumerate(lines):
        F.text(ax, 43.0, 53.0 - k * 3.2, s, va="center")


def bump(centre, width):
    return np.exp(-(((H - centre) / width) ** 2))


def peak(ax, time, values, colour):
    k = values.argmax()
    ax.plot(
        time[k],
        values[k] + 1.0,
        marker="v",
        ms=F.marker_size("v") * 0.8,
        color=colour,
        mec="none",
        ls="none",
    )


def dispatch(ax):
    profiles = [
        0.8 + 0.18 * bump(10.75, 2.5) + 0.08 * bump(14.75, 2.5),
        0.8 + 0.1 * bump(9.75, 1.8) + 0.17 * bump(15.25, 2.1),
        0.8 + 0.2 * bump(9.75, 2.4) + 0.19 * bump(17.25, 2.2),
    ]
    base = profiles[-1]
    result = base.copy()
    result[W] -= 0.1 * base[W]
    result[H >= 12] += 0.1 * base[W].sum() / np.sum(H >= 12)
    assert sum(W[s.argmax()] for s in profiles) == 2
    assert np.isclose(result.sum(), base.sum()) and result.max() > base.max()

    F.text(
        ax,
        0,
        33.2,
        "Possible daily profiles from the ranks of errors on 28 earlier days",
        va="center",
    )
    for x, width in [(2, 30), (45, 34)]:
        ax.axvspan(
            x + width / 3,
            x + width / 2,
            ymin=7 / 60,
            ymax=30.5 / 60,
            facecolor=F.tint(BLUE, 0.12),
            edgecolor="none",
            zorder=0,
        )
    for s, y in zip(profiles, [23, 15, 7], strict=True):
        time = 2 + H / 24 * 30
        level = y + 0.65 + 22 * (s - 0.8)
        ax.plot(time, level, color=F.INK, lw=N.LW["secondary"])
        ax.plot([2, 32], [y, y], color=F.LIGHT_RULE, lw=N.LW["reference"], zorder=0)
        peak(ax, time, level, F.INK)
    ax.annotate(
        "",
        xy=(43.5, 10),
        xytext=(33, 10),
        arrowprops=dict(
            arrowstyle="-|>",
            lw=N.LW["reference"],
            color=F.INK,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=6,
        ),
    )
    F.text(ax, 38.25, 11.3, "use heat\nstore", ha="center", va="bottom", linespacing=1.1)

    time = 45 + H / 24 * 34
    ax.plot([45, 79], [7, 7], color=F.LIGHT_RULE, lw=N.LW["reference"], zorder=0)
    for values, colour, style in [(base, N.SECONDARY, (0, (2.3, 1.3))), (result, F.INK, "solid")]:
        level = 9.5 + 84 * (values - 0.8)
        ax.step(time, level, where="mid", color=colour, lw=N.LW["secondary"], ls=style)
        peak(ax, time, level, colour)
    for x, lines in [
        (17, ["Peak in four-hour window", "2 of 3 example profiles"]),
        (62, ["Peak during recharge", "higher in this example"]),
    ]:
        for i, line in enumerate(lines):
            F.text(ax, x, 4.6 - 2.8 * i, line, ha="center", va="center")


if __name__ == "__main__":
    fig, ax = F.canvas("half", F.ROW["bottom"])
    score(fig, ax)
    dispatch(ax)
    fig.savefig(
        HERE / "draft/figures/meta_framework_e.pdf",
        transparent=True,
        bbox_inches=None,
        metadata={"CreationDate": None, "ModDate": None},
    )
