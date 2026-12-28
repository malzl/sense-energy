"""Conditional intervals and variation over training runs use different columns."""

from pathlib import Path

import numpy as np
import pandas as pd


def fmt(x, k=1):
    """Retain the sign of a small estimate or interval endpoint near zero."""
    if k == 1 and 0 < abs(x) < 0.05:
        k = 2
    if abs(x) < 0.5 * 10 ** (-k):
        x = 0
    return f"${x:.{k}f}$" if x < 0 else f"{x:.{k}f}"


def iv(x, y):
    return "[" + fmt(x) + ", " + fmt(y) + "]"


def length_table(root, table, row):
    v = pd.read_csv(Path(root) / "study_history.csv")
    assert len(v) == 20 and np.allclose(v.distortion, v.withheld - v.reused)
    text = ""
    for src, label in (("sense", "SENSE"), ("uci", "Portugal")):
        if src == "uci":
            text += "\\midrule\n"
        for x in v.query("data==@src and share==70").sort_values("epoch").itertuples():
            text += row(
                label if x.epoch == 1 else "",
                x.epoch,
                fmt(x.recorded_v),
                fmt(x.reused),
                fmt(x.withheld),
                fmt(x.recorded),
                fmt(x.distortion),
                iv(x.distortion14_lo, x.distortion14_hi),
                fmt(x.recorded_error),
                fmt(x.change),
            )
    return table(
        r"\textbf{After 16 epochs, training dates understated the benefit of seven days of history.} We used two days for 70\% of training forecasts. For seven days relative to two, $V^*$ predicts the percentage reduction in CRPS on training dates. We measured $V_r$ on training dates and $V_w$ on the same dates held out. The gap prediction $P$, gap $\Gamma$, interval, prediction error and change from equal shares $\Delta\Gamma$ are in percentage points.",
        "length",
        "lrrrrrrrrr",
        [
            "Dataset",
            "Epochs",
            r"$V^*$",
            r"$V_r$",
            r"$V_w$",
            r"$P$",
            r"$\Gamma$",
            r"95\% interval",
            r"$\Gamma-P$",
            r"$\Delta\Gamma$",
        ],
        text,
    )


def seed_table(root, table, row):
    a = pd.read_csv(Path(root) / "study_seeds.csv")
    b = pd.read_csv(Path(root) / "study_repeat.csv")
    text = ""
    for src, label in (("sense", "SENSE"), ("uci", "Portugal")):
        if src == "uci":
            text += "\\midrule\n"
        x = a.query("data==@src and share==70 and epoch==16").set_index(["condition", "rep"])
        y = b.query("data==@src and epoch==16").set_index("rep")
        for i in range(4):
            t = x.loc["fixed" if i else "original", i]
            r = y.loc[i]
            w = x.loc["fresh", i] if i else None
            text += row(
                label if not i else "",
                str(i) if i else "Original",
                fmt(t.g, 3),
                fmt(t["shift"]),
                fmt(t.predicted),
                *(["--"] * 3 if i == 0 else [fmt(w.g, 3), fmt(w["shift"]), fmt(w.predicted)]),
                fmt(r.reused),
                fmt(r.withheld),
                fmt(r.distortion),
            )
    return table(
        r"\textbf{The ranking of issue times reversed in every repeat.} We varied the optimisation seed and repeated each fit with new assignments. Every fit with equal shares predicted higher CRPS at midnight ($V^*<0$) for 70\% early forecasts. The advantage $g$ of the assigned setting is in scaled CRPS. The predicted and measured gaps $P$ and $\Gamma$ are in percentage points. The final columns give $V_r$ and $V_w$ in per cent and $\Gamma$ from separate fivefold comparisons.",
        "seedrep",
        "llrrrrrrrrr",
        [
            "Dataset",
            "Repeat",
            r"\multicolumn{3}{c}{Original assignments}",
            r"\multicolumn{3}{c}{New assignments}",
            r"\multicolumn{3}{c}{Fivefold estimates}",
        ],
        text,
        [
            "",
            "",
            r"$g$",
            r"$P$",
            r"$V^*$",
            r"$g$",
            r"$P$",
            r"$V^*$",
            r"$V_r$",
            r"$V_w$",
            r"$\Gamma$",
        ],
    )


def additions(root, table, row):
    return dict(
        length=length_table(root, table, row),
        seedrep=seed_table(root, table, row),
    )
