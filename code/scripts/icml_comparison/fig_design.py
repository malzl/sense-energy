"""Draw a numerical example of the three inputs on a common time axis."""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
FIGURE = ROOT / "results/papers/icml_time_scale/figures/design.pdf"
WIDTH, HEIGHT = 6.7 * 72, 1.90 * 72
INK, GREY = "#172733", "#465866"
EDGE, GUIDE = "#B5C3CC", "#DBE3E8"
STYLES = [
    ("Direct", "30 min means", "#CF6626", "s"),
    ("Repeated", "3 copies per mean", "#24669A", "o"),
    ("Original", "10 min readings", "#138575", "^"),
]


def example():
    # Illustrate one common rank without implying that quantiles are additive.
    raw = np.array([2, 3, 4, 5, 9, 7, 6, 4, 2])
    means = raw.reshape(-1, 3).mean(axis=1)
    history = [means, np.repeat(means, 3), raw]
    forecasts = [[7], [5, 8, 5], [7, 10, 7]]
    for readings, quantiles in zip(history, forecasts, strict=True):
        np.testing.assert_array_equal(readings.reshape(3, -1).mean(axis=1), means)
        assert len(readings) == len(quantiles) * 3
    return history, forecasts


def draw():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.3, "text.color": INK,
        "pdf.fonttype": 42, "pdf.compression": 9,
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.axis("off")

    def label(x, y, text, size=8.3, colour=INK, bold=False, align="center"):
        ax.text(x, y, text, ha=align, va="center", color=colour, fontsize=size,
                weight="bold" if bold else "regular")

    # One physical block spans 30 minutes throughout the example.
    start, block = 91, 67
    issue, end = start + 3 * block, start + 4 * block
    low, high = 17, 114
    ax.fill_between([issue, end], low, high, color="#F1F4F6", edgecolor="none")
    for i, t in enumerate(["−90", "−60", "−30", "0", "+30 min"]):
        x = start + i * block
        axis = i == 3
        ax.plot([x, x], [low, high], color=GREY if axis else GUIDE,
                lw=0.85 if axis else 0.6, ls=(0, (3, 2)) if axis else "-")
        label(x, 8, t, 8, GREY)
    label(5, 125, "Model input", 9, bold=True, align="left")
    label((start + issue) / 2, 125, "Observed values", 9, bold=True)
    label((issue + end) / 2, 125, "Quantiles", 9, bold=True)
    label(425, 125, "30 min mean", 9, bold=True)
    ax.plot([4, WIDTH - 4], [high, high], color=EDGE, lw=0.7)
    for k in (1, 2):
        y = low + k * (high - low) / 3
        ax.plot([4, WIDTH - 4], [y, y], color=GUIDE, lw=0.55)
    history, forecasts = example()
    for row, ((name, caption, colour, marker), past, q) in enumerate(
        zip(STYLES, history, forecasts, strict=True)
    ):
        cy = high - (row + 0.5) * (high - low) / 3
        label(5, cy + 5.7, name, 9, colour, True, "left")
        label(5, cy - 5.7, caption, 8, GREY, align="left")
        size = 4.8 if marker != "^" else 5.5
        step = block / len(q)
        centres = start + (np.arange(len(past)) + 0.5) * step
        y = cy - 4.5 + 2.0 * (past - 5.5)
        edges = np.linspace(start + 1, issue - 1, len(past) + 1)
        edges[1:-1] = start + np.arange(1, len(past)) * step
        ax.stairs(y, edges, baseline=None, lw=1.1, color=colour, zorder=3)
        ax.plot(centres, y, ls="none", marker=marker, ms=size, mfc=colour,
                mec="white", mew=0.4, zorder=4)
        for x, v, value in zip(centres, y, past, strict=True):
            label(x, v + 7, f"{value:g}", 8)
        for j, value in enumerate(q):
            label(issue + step * (j + 0.5), cy, str(value), 9, bold=True)
        ax.annotate("", xy=(378, cy), xytext=(362, cy),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.8, mutation_scale=8))
        if len(q) > 1:
            label(458, cy, "(" + " + ".join(map(str, q)) + ") / 3 =", 8, align="right")
        label(468 if len(q) > 1 else 428, cy, f"{np.mean(q):g}", 9.5, bold=True)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, metadata={"CreationDate": None, "Creator": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
