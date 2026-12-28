"""Plot all 24 comparisons and check the reported values against the estimates."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import os

HERE = Path(__file__).resolve().parent
DEST = Path(os.environ.get("AUDIT_FIGURES", HERE.parents[1] / "figures"))
DEST.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(HERE / "tables/estimates.csv")
idx = df.set_index(["source", "model", "stage", "arm", "metric"])
srcs = ["sense", "uci", "noaa", "seattle", "redset", "favorita", "cases", "admissions"]
names = [
    "SENSE",
    "Portugal",
    "Temperature",
    "Traffic speed",
    "Cloud workload",
    "Transactions",
    "COVID-19 cases",
    "Admissions",
]
models = ["bolt", "t3", "t0"]
mnames = ["Chronos-Bolt Tiny", "TimesFM 3.0", "T0 gamma"]
ink = "#1A3448"
warm = "#B3461A"
green = "#00766F"
blue = "#246397"
gray = "#455767"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": ink,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)


def point(s, m, k, a, t):
    return idx.loc[s, m, k, a, t]


def forest(later):
    if later:
        queries = [("later", "contrast", "early"), ("later", "contrast", "midnight")]
        labels = ["Early forecast", "Updated forecast"]
        colors = [gray, blue]
        label = "Reduction in CRPS after training for both issue times (%)"
        dest = "laterdomains"
    else:
        queries = [("selected", "fixed", "gap_pp"), ("selected", "alternate", "gap_pp")]
        labels = ["Training at the early time only", "Alternating issue times"]
        colors = [warm, green]
        label = "Withheld estimate minus training estimate (percentage points)"
        dest = "domains"
    vals = np.stack(
        [point(s, m, *q)[["lo", "hi"]].values for s in srcs for m in models for q in queries]
    )
    assert np.isfinite(vals).all()
    lo = min(-3, vals.min() - 1)
    hi = vals.max() + 1
    step = 5 if hi - lo > 17 else 4
    ticks = np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.98), sharey=True)
    fig.subplots_adjust(left=0.208, right=0.988, top=0.827, bottom=0.15, wspace=0.115)
    for i, (m, ax) in enumerate(zip(models, axes, strict=True)):
        ax.set_xlim(lo, hi)
        ax.set_ylim(7.5, -0.5)
        ax.tick_params(which="both", length=0, pad=4)
        ax.set_yticks(range(8), names, fontsize=9)
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_axisbelow(True)
        ax.axvline(0, color="#899AA6", linewidth=0.9)
        ax.grid(axis="x", color="#DDE4E7", linewidth=0.65)
        for j, s in enumerate(srcs):
            if j % 2 == 0:
                ax.axhspan(j - 0.5, j + 0.5, facecolor="#f1f5f7", zorder=-4)
            for k, q in enumerate(queries):
                r = point(s, m, *q)
                assert r.lo <= r.value <= r.hi
                yy = j + [-0.16, 0.16][k]
                ax.hlines(yy, r.lo, r.hi, color=colors[k], lw=1.35)
                ax.scatter(
                    r.value,
                    yy,
                    color=colors[k],
                    marker=["o", "s"][k],
                    s=22,
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=3,
                )
        ax.set_title(mnames[i], weight="bold", size=9.6, pad=7)
    marks = [
        Line2D([], [], color=c, marker=k, lw=1.35, markersize=4.5)
        for c, k in zip(colors, ["o", "s"], strict=True)
    ]
    fig.legend(
        marks,
        labels,
        ncol=2,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 1.005),
        fontsize=9,
    )
    fig.text(0.56, 0.023, label, ha="center", fontsize=9)
    fig.savefig(
        DEST / (dest + ".pdf"), metadata={"Creator": "Forecast updates", "CreationDate": None}
    )
    plt.close(fig)


def table():
    keys = [
        ("selected", "fixed", "train"),
        ("selected", "fixed", "held"),
        ("selected", "fixed", "gap_pp"),
        ("selected", "alternate", "gap_pp"),
        ("selected", "contrast", "gap_pp"),
        ("later", "fixed", "benefit"),
        ("later", "alternate", "benefit"),
        ("later", "contrast", "early"),
        ("later", "contrast", "midnight"),
    ]
    labels = [
        "training",
        "withheld",
        "gap_early_only",
        "gap_alternating",
        "reduction_in_gap",
        "update_early_only",
        "update_alternating",
        "gain_early",
        "gain_update",
    ]
    rows = []
    for src, name in zip(srcs, names, strict=True):
        for m, model in zip(models, mnames, strict=True):
            row = dict(dataset=name, model=model)
            for key, lab in zip(keys, labels, strict=True):
                item = point(src, m, *key)
                for col in ["value", "lo", "hi"]:
                    row[lab + ("_" + col if col != "value" else "")] = item[col]
            rows.append(row)
    data = pd.DataFrame(rows)
    assert len(data) == 24
    pd.testing.assert_frame_equal(
        data, pd.read_csv(HERE / "tables/comparisons.csv"), atol=1e-10, rtol=0
    )
    return data


if __name__ == "__main__":
    table()
    for later in (False, True):
        forest(later)
