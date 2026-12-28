"""Aggregate four-hour hospital example for the SENSE application section.

Panel a: orange dashed is the fixed 08:00 to noon window, teal solid the best four hours in
hindsight; the dotted line marks the 10% target used in panel b. Panel b shows outcomes in a blue
ramp, so no colour has two meanings in the figure. The four forecast rules sit between the two
references, separated from them by space alone. The numbers quoted in the text are in the caption.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures import DASH, WIDTH, blue, gray, grid, letter, light, mid, orange, save, src, teal

RULES = [("morning", "08:00 to noon", orange, DASH["dashed"]),
         ("any_start", "Best four hours in hindsight", teal, DASH["solid"])]
ROWS = [  # key, label, vertical position; the four forecast rules sit between the references
    ("morning", "08:00 to noon", 0.0),
    ("timing", "Peak timing", 1.4),
    ("history", "History", 2.4),
    ("value_mix", "Direct prediction", 3.4),
    ("nested_mix", "Nested spans", 4.4),
    ("hindsight", "Hindsight", 5.8),
]
OUTCOMES = [("Full", blue), ("Partial", mid), ("None", light)]


def gaps_panel(f, curves):
    ax = f.add_axes([0.083, 0.235, 0.36, 0.7])
    ax.set(xlim=(-0.3, 20.4), ylim=(0, 104), yticks=[0, 25, 50, 75, 100])
    ax.set_xticks([0, 5, 10, 15, 20], ["0+", "5", "10", "15", "20"])
    ax.set_ylabel("Days reaching target (%)")
    ax.set_xlabel("Target (% of historical mean imports)")
    ax.grid(axis="y", color=grid, lw=0.5)
    ax.set_axisbelow(True)
    ax.axvline(10, ymax=0.76, ls=(0, (1, 1.6)), lw=0.7, color=gray, zorder=1)
    for col, label, c, ls in RULES:
        ax.plot(curves.target_pct, curves[col], color=c, ls=ls, lw=1.5, label=label, zorder=3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=2.6)


def outcome_panel(f, p):
    keys = [k for k, _, _ in ROWS]
    full = p.loc[keys, "full"].to_numpy()
    pos = p.loc[keys, "positive"].to_numpy()
    assert np.round(full).astype(int).tolist() == [20, 25, 28, 28, 29, 42]
    assert (np.diff(full[1:5]) > 0).all() and (full <= pos).all() and (pos <= 100).all()
    b = f.add_axes([0.682, 0.235, 0.3, 0.64])
    yy = np.array([y for _, _, y in ROWS])
    b.set(xlim=(0, 100), ylim=(6.3, -0.5), xticks=[0, 25, 50, 75, 100])
    lefts = [np.zeros_like(full), full, pos]
    widths = [full, pos - full, 100 - pos]
    for (name, c), x0, w in zip(OUTCOMES, lefts, widths, strict=True):
        b.barh(yy, w, left=x0, height=0.68, color=c, edgecolor="white", linewidth=0.5, label=name)
    b.set_yticks(yy, [label for _, label, _ in ROWS])
    b.tick_params(axis="y", length=0, pad=3)
    b.spines["left"].set_visible(False)
    b.set_xlabel("Days (%)")
    b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.0,
             handleheight=0.9, columnspacing=1.2)


def draw():
    curves = pd.read_csv(src / "hospital_gaps.csv")
    raw = pd.read_csv(src / "hospital_choices.csv")
    p = raw.loc[raw.ref == "history"].pivot(index="method", columns="metric", values="mean")
    ten = curves.loc[curves.target_pct == 10].iloc[0]
    np.testing.assert_allclose(
        [ten.morning, ten.any_start], p.loc[["morning", "hindsight"], "full"]
    )
    first = curves.iloc[0]
    assert first.target_pct == 0  # the 0+ point: a strictly positive gap
    assert (round(first.morning), round(ten.morning), round(ten.any_start)) == (63, 20, 42)
    assert (curves.morning <= curves.any_start).all()
    assert (p.full <= p.fraction).all() and (p.fraction <= p.positive).all()
    f = plt.figure(figsize=(WIDTH, 2.14))
    letter(f, 0.003, 0.994, "a")
    letter(f, 0.492, 0.994, "b")
    gaps_panel(f, curves)
    outcome_panel(f, p)
    save(f, "hospital")


if __name__ == "__main__":
    draw()
