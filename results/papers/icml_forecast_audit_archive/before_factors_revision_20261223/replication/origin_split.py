"""In-sample gaps by the forecast origin at which each target was trained.

One figure and two appendix tables. In the electricity comparison every date keeps
one origin for the whole fit. In the eight-dataset comparison every target
alternates between two origins, and the halves differ only in the first of them.
"""

import argparse
import os
from pathlib import Path

import pandas as pd

import figure_style as fs
from grid_view import MODELS

HERE = Path(__file__).parent
DOMAIN_MODELS = {"bolt": "Chronos-Bolt Tiny", "t3": "TimesFM 3.0", "t0": "T0 gamma"}
STAGES = {"1": "1", "2": "2", "4": "4", "8": "8", "16": "16", "selected": "Validation"}
SOURCES = ("sense", "uci")


def dates():
    d = pd.read_csv(HERE / "tables/exposure_halves.csv")
    d = d[(d.metric == "gap") & (d.half != "contrast")]
    return d.set_index(["schedule", "model", "decay", "src", "half"], verify_integrity=True).sort_index()


def targets():
    d = pd.read_csv(HERE / "domains/tables/halves.csv", dtype={"stage": str})
    return d[d.metric == "gap"].set_index(
        ["arm", "stage", "model", "source", "half"], verify_integrity=True
    ).sort_index()


def num(x, d=1):
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s


def cell(r):
    return f"${num(r.value)}$ [${num(r.lo)}$, ${num(r.hi)}$]"


def date_table():
    d = dates().loc["balanced"]
    rows = []
    for model, label in MODELS.items():
        for decay, title in (("flat", "Constant"), ("linear", "Decay")):
            line = [label if decay == "flat" else "", title]
            for src in SOURCES:
                q = d.loc[(model, decay, src)]
                line += [cell(q.loc["at_1630"]), cell(q.loc["at_midnight"])]
                line.append(f"${num(q.loc['all'].value)}$")
            rows.append(" & ".join(line) + r"\\")
    return "\n".join(rows)


def epoch_table():
    d = targets()
    rows = []
    for stage, label in STAGES.items():
        one = d.loc[("fixed", stage)].value.xs("all", level="half")
        alt = d.loc[("alternate", stage)]
        half = {h: alt.xs(h, level="half") for h in ("all", "first_early", "first_update")}
        diff = alt.xs("contrast", level="half")
        opposite = (half["first_early"].value * half["first_update"].value < 0).sum()
        line = [
            label,
            f"${one.median():.1f}$",
            *(f"${half[h].value.abs().median():.1f}$" for h in half),
            f"{opposite}",
            f"{((diff.lo > 0) | (diff.hi < 0)).sum()}",
        ]
        rows.append(" & ".join(line) + r"\\")
    return "\n".join(rows)


def figure(out):
    a, b = dates().loc["balanced"], targets().loc[("alternate", "selected")]
    groups = [
        ("at_1630", "first_early", "first trained at the earlier origin", fs.EARLY, "o"),
        ("at_midnight", "first_update", "first trained at the later origin", fs.MIDNIGHT, "^"),
        ("all", "all", "all targets", fs.VARIED, "s"),
    ]
    fig = fs.figure(fs.TEXT_WIDTH, 1.85)
    axes = fig.subplots(1, 2, sharex=True, width_ratios=[1, 1])
    for ax, data, names, title in [
        (axes[0], a, MODELS, "Each date keeps one origin"),
        (axes[1], b, DOMAIN_MODELS, "Each target alternates between origins"),
    ]:
        for i, model in enumerate(names):
            for j, (first, second, _, colour, marker) in enumerate(groups):
                x = data.loc[model].xs(first if ax is axes[0] else second, level="half").value
                y = i + (j - 1) * 0.25
                ax.plot([x.min(), x.max()], [y, y], color=colour, lw=0.8, alpha=0.45, zorder=2)
                ax.plot(x, [y] * len(x), marker, color=colour, ms=3.4, mew=0, alpha=0.85, zorder=3)
        ax.set_yticks(range(len(names)), list(names.values()))
        ax.set_ylim(len(names) - 0.45, -0.55)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=fs.INK, lw=0.6, zorder=1)
        fs.heading(ax, "ab"[ax is axes[1]], title)
    axes[0].set_xticks(range(-15, 21, 5))
    fig.supxlabel("In-sample gap (percentage points)", fontsize=fs.LABEL)
    handles = fs.key_handles([(k, lab, c, m) for k, _, lab, c, m in groups], size=4.2)
    fig.legend(handles=handles, ncol=3, loc="outside upper center")
    fs.save(fig, out, "origin_split")


def check():
    text = (HERE.parent / "supplements.tex").read_text()
    for body in (date_table(), epoch_table()):
        assert body in text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true")
    if ap.parse_args().tables:
        print(date_table(), epoch_table(), sep="\n\n")
    else:
        out = Path(os.environ.get("AUDIT_FIGURES", HERE.parent / "figures"))
        out.mkdir(parents=True, exist_ok=True)
        figure(out)
