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
    """Figure 3 (gap after the two schedules) and the appendix figure (accuracy on later dates)."""
    import sys

    sys.path.insert(0, str(HERE.parent))
    import figure_style as fs

    if later:
        queries = [("later", "contrast", "early"), ("later", "contrast", "midnight")]
        labels = ["early forecast", "update"]
        colors = [fs.EARLY, fs.MIDNIGHT]
        label = "Reduction in CRPS from training at both issue times (%)"
        dest = "laterdomains"
    else:
        queries = [("selected", "fixed", "gap_pp"), ("selected", "alternate", "gap_pp")]
        labels = ["trained at the early issue time", "issue time alternated between epochs"]
        colors = [fs.TRAIN_RECORDS, fs.VARIED]
        label = "Gap: benefit on withheld records minus benefit on training records (percentage points)"
        dest = "domains"
    vals = np.stack(
        [point(s, m, *q)[["lo", "hi"]].values for s in srcs for m in models for q in queries]
    )
    assert np.isfinite(vals).all()
    lo = min(-3, vals.min() - 1)
    hi = vals.max() + 1
    step = 5 if hi - lo > 17 else 4
    ticks = np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step
    with fs.plt.rc_context(fs.STYLE):
        fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 3.15), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True, sharex=True)
        for i, (m, ax) in enumerate(zip(models, axes, strict=True)):
            fs.heading(ax, "abc"[i], mnames[i])
            ax.set_xlim(lo, hi)
            ax.set_ylim(7.5, -0.5)
            ax.set_yticks(range(8), names)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xticks(ticks)
            ax.axvline(0, color=fs.INK, lw=0.6, zorder=1)
            for j, s in enumerate(srcs):
                for k, q in enumerate(queries):
                    r = point(s, m, *q)
                    assert r.lo <= r.value <= r.hi
                    yy = j + [-0.17, 0.17][k]
                    ax.plot([r.lo, r.hi], [yy, yy], color=colors[k], lw=1.1, solid_capstyle="butt", zorder=2)
                    ax.plot(r.value, yy, marker=["o", "s"][k], ms=3.8, color=colors[k], mec=colors[k], zorder=3)
        handles = [Line2D([], [], color=c, marker=k, lw=1.1, ms=3.8) for c, k in zip(colors, ["o", "s"], strict=True)]
        fig.supxlabel(label, fontsize=fs.LABEL)
        fig.legend(handles, labels, ncol=2, loc="outside upper center")
        fig.savefig(DEST / (dest + ".pdf"), metadata=fs.PDF_META)
        fs.plt.close(fig)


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
