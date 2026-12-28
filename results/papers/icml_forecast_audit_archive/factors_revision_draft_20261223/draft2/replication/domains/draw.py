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


def forest(later):
    """Bias after the two schedules (main text) and accuracy on later dates (appendix)."""
    import sys

    sys.path.insert(0, str(HERE.parent))
    import figure_style as fs

    if later:
        queries = [("later", "contrast", "early"), ("later", "contrast", "midnight")]
        labels = ["early forecast", "update"]
        colors, markers = [fs.EARLY, fs.MIDNIGHT], ["o", "^"]
        label = "Reduction in CRPS from training at both origins (%)"
        dest = "laterdomains"
    else:
        queries = ["early", "both"]
        labels = ["trained at the earlier origin", "origin alternated between passes"]
        colors, markers = [fs.TRAIN_RECORDS, fs.VARIED], ["o", "s"]
        label = "Bias (% of the held-out loss at the earlier origin)"
        dest = "domains"
    import bias

    def point(s, m, *q):
        if later:
            return idx.loc[s, m, *q]
        return bias.one("bias", study="domains", src=s, model=m, trained="".join(q), setting="selected")

    draw = [(s, m, *(q if later else (q,))) for s in srcs for m in models for q in queries]
    vals = np.stack([point(*k)[["lo", "hi"]].to_numpy(float) for k in draw])
    assert np.isfinite(vals).all()
    lo = min(-3, vals.min() - 1)
    hi = vals.max() + 1
    step = 5 if hi - lo > 17 else 4
    ticks = np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step
    with fs.plt.rc_context(fs.STYLE):
        fig = fs.plt.figure(figsize=(fs.TEXT_WIDTH, 2.15), layout="constrained")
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
                    r = point(s, m, *(q if later else (q,)))
                    assert r.lo <= r.value <= r.hi
                    yy = j + [-0.17, 0.17][k]
                    ax.plot([r.lo, r.hi], [yy, yy], color=colors[k], lw=1.1, solid_capstyle="butt", zorder=2)
                    ax.plot(r.value, yy, marker=markers[k], ms=3.8, color=colors[k], mec=colors[k], zorder=3)
        handles = [Line2D([], [], color=c, marker=k, lw=1.1, ms=3.8) for c, k in zip(colors, markers, strict=True)]
        fig.supxlabel(label, fontsize=fs.LABEL)
        fig.legend(handles, labels, ncol=2, loc="outside upper center")
        fig.savefig(DEST / (dest + ".pdf"), metadata=fs.PDF_META)
        fs.plt.close(fig)


def backtests():
    """The in-sample gap during training, and both backtests against the benefit on later dates. Not in the current paper."""
    import sys

    sys.path.insert(0, str(HERE.parent))
    import figure_style as fs

    epochs = [1, 2, 4, 8, 16]
    with fs.plt.rc_context(fs.STYLE):
        fig = fs.figure(fs.TEXT_WIDTH, 2.2)
        a, b = fig.subplots(1, 2)
        for ax in (a, b):
            ax.spines[["left", "bottom"]].set_visible(True)
        fs.heading(a, "a", "In-sample gap during training")
        for arm, colour, marker, label in [
            ("fixed", fs.EARLY, "o", "trained at the earlier origin"),
            ("alternate", fs.VARIED, "s", "origin alternated between passes"),
        ]:
            y = np.array(
                [[point(s, m, str(e), arm, "gap_pp").value for e in epochs] for s in srcs for m in models]
            )
            a.plot(epochs, y.T, color=colour, lw=0.5, alpha=0.3, zorder=2)
            a.plot(epochs, np.median(y, 0), color=colour, lw=1.6, marker=marker, ms=4, label=label, zorder=3)
        a.set_xscale("log", base=2)
        a.set_xticks(epochs, epochs)
        a.minorticks_off()
        a.axhline(0, color=fs.LIGHT, lw=0.6, zorder=0.5)
        a.set_xlabel("Passes over each target")
        a.set_ylabel("In-sample gap (points)")
        a.legend(loc="upper left")

        fs.heading(b, "b", "Backtest and later dates")
        later, seen, held = (
            np.array([point(s, m, stage, "fixed", k).value for s in srcs for m in models])
            for stage, k in [("later", "benefit"), ("selected", "train"), ("selected", "held")]
        )
        b.plot([-20, 50], [-20, 50], color=fs.LIGHT, lw=0.8, zorder=0.5)
        b.vlines(later, seen, held, color=fs.LIGHT, lw=0.6, zorder=1)
        b.plot(later, seen, "o", color=fs.TRAIN_RECORDS, ms=3.8, mew=0, label="in-sample", zorder=3)
        b.plot(later, held, "D", mfc="white", mec=fs.WITHHELD, ms=3.4, mew=0.8, label="held out", zorder=2)
        b.set_xlim(-6, 50)
        b.set_ylim(-18, 42)
        b.set_xlabel("Benefit of updating on later dates (%)")
        b.set_ylabel("Benefit in the backtest (%)")
        b.legend(loc="upper left")
        fig.savefig(DEST / "backtests.pdf", metadata=fs.PDF_META)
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
    backtests()
