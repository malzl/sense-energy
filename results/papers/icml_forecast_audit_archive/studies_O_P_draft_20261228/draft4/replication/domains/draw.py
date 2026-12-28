"""Plot all 24 comparisons and check the reported values against the estimates."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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


def intervals(fig, queries, point, looks, letters, limits, heads=True):
    """Eight datasets by three models: one column of intervals per model."""
    import figure_style as fs

    axes = fig.subplots(1, 3, sharey=True, sharex=True)
    for i, (m, ax) in enumerate(zip(models, axes, strict=True)):
        fs.heading(ax, letters[i], mnames[i] if heads else "")
        ax.set_xlim(*limits)
        ax.set_ylim(7.5, -0.5)
        ax.set_yticks(range(8), names)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.set_xticks(np.arange(np.ceil(limits[0] / 10), np.floor(limits[1] / 10) + 1) * 10)
        ax.axvline(0, color=fs.INK, lw=0.6, zorder=1)
        for j, s in enumerate(srcs):
            for k, (q, (_, colour, marker)) in enumerate(zip(queries, looks, strict=True)):
                r = point(s, m, q)
                assert limits[0] < r.lo <= r.value <= r.hi < limits[1]
                yy = j + [-0.17, 0.17][k]
                ax.plot([r.lo, r.hi], [yy, yy], color=colour, lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot(r.value, yy, marker=marker, ms=3.6, color=colour, mec=colour, zorder=3)


def key(fig, looks):
    """Legend above one row of panels."""
    handles = [Line2D([], [], color=c, marker=k, lw=1.1, ms=3.8) for _, c, k in looks]
    fig.legend(handles, [n for n, _, _ in looks], ncol=2, loc="outside upper center")


def finish(fig, dest):
    import figure_style as fs

    fig.savefig(DEST / (dest + ".pdf"), metadata=fs.PDF_META)
    fs.plt.close(fig)


def schedules():
    import figure_style as fs

    return [("trained at the earlier origin only", fs.EARLY, "o"), ("alternating between both origins", fs.VARIED, "s")]


def updates():
    """Main text. Top: bias of the in-sample backtest under each schedule. Bottom: what alternating changes on later dates,
    for the early forecast and for the update."""
    import sys

    sys.path.insert(0, str(HERE.parent))
    import bias
    import figure_style as fs

    forecasts = [("early forecast", fs.EARLY, "o"), ("update", fs.MIDNIGHT, "^")]
    with fs.plt.rc_context(fs.STYLE):
        fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 3.9), layout="constrained")
        top, low = fig.subfigures(2, 1)
        intervals(top, ("early", "both"), lambda s, m, q: bias.one("bias", study="domains", src=s, model=m, trained=q, setting="selected"), schedules(), "abc", (-17, 30))
        top.supxlabel("Bias of a backtest on training dates (%)", fontsize=fs.LABEL)
        key(top, schedules())
        intervals(low, ("early", "midnight"), lambda s, m, q: idx.loc[s, m, "later", "contrast", q], forecasts, "def", (-13, 27), heads=False)
        low.supxlabel("Reduction in CRPS on later dates from alternating (%)", fontsize=fs.LABEL)
        key(low, forecasts)
        finish(fig, "updates")


def benefit():
    """Appendix: change in the benefit of updating on later dates, relative to the pretrained model, under each schedule."""
    import sys

    sys.path.insert(0, str(HERE.parent))
    import figure_style as fs

    with fs.plt.rc_context(fs.STYLE):
        fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.15), layout="constrained")
        intervals(fig, ("fixed", "alternate"), lambda s, m, q: idx.loc[s, m, "later", q, "change_in_benefit"], schedules(), "abc", (-21, 19))
        fig.supxlabel("Change in the benefit of updating (percentage points)", fontsize=fs.LABEL)
        key(fig, schedules())
        finish(fig, "benefitchange")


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
    updates()
    benefit()
