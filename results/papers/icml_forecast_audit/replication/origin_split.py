"""Bias of the in-sample backtest by the forecast origin at which each target was trained.

Two figures and an appendix table. In the electricity comparison every date keeps
one origin for the whole fit, and the share of dates at each origin varies. In the
eight-dataset comparison every target alternates between two origins, and the halves
differ only in the first of them.
"""

import argparse
import os
from pathlib import Path

import bias
import figure_style as fs
import pandas as pd

HERE = Path(__file__).parent
DOMAIN_MODELS = {"bolt": "Chronos-Bolt Tiny", "t3": "TimesFM 3.0", "t0": "T0 gamma"}
STAGES = {"1": "1", "2": "2", "4": "4", "8": "8", "16": "16", "selected": "Validation"}
SHARES = (0, 10, 30, 50, 70, 90, 100)
PRETRAINED = ("bolt_tiny", "bolt_mini", "c2", "c2_lora", "ttm")


def dates():
    """Bias by group of dates and share trained at 16:30: ten combinations of pretrained model and dataset, constant rate."""
    d = bias.shares().query("setting == 'common' and decay == 'flat'")
    d = d[d.metric.str.startswith("bias_") & d.model.isin(PRETRAINED)]
    d = d.assign(share=d.metric.str[5:].astype(int))
    return d.pivot(index=["dates", "share"], columns=["model", "src"], values="value")


def targets():
    d = pd.read_csv(HERE / "practice/tables/bias_targets.csv", dtype={"stage": str})
    return d.set_index(["arm", "stage", "model", "source", "half"], verify_integrity=True).sort_index()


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


GROUPS = [
    ("at_1630", "first_early", fs.EARLY, "o"),
    ("at_midnight", "first_update", fs.MIDNIGHT, "^"),
    ("all", "all", fs.VARIED, "s"),
]


def divided(out):
    """Main text: every date keeps one origin, and the share of the dates at 16:30 varies."""
    fig = fs.figure(3.25, 2.1)
    a = fig.subplots()
    d = dates()
    fs.zero(a, "y")
    for (name, _, colour, marker), label in zip(GROUPS, ("dates trained at 16:30", "dates trained at midnight", "all dates"), strict=True):
        y = d.loc[name]
        assert y.shape == (7 if name == "all" else 5, 10)
        a.plot(y.index, y, color=colour, lw=0.5, alpha=0.3, zorder=2)
        a.plot(y.index, y.median(axis=1), color=colour, lw=1.6, marker=marker, ms=4, zorder=3, label=label)
    a.set_xticks(SHARES)
    a.set_xlabel("Dates trained at 16:30 (%)")
    a.set_ylabel("Bias (%)")
    fig.legend(*a.get_legend_handles_labels(), ncol=2, loc="outside upper center")
    fs.save(fig, out, "divided")


def halves(out):
    """Appendix: every target alternates, split by the origin it met first."""
    fig = fs.figure(0.62 * fs.TEXT_WIDTH, 1.9)
    b = fig.subplots()
    v = targets().loc[("alternate", "selected")].value
    for i, model in enumerate(DOMAIN_MODELS):
        for j, (_, half, colour, marker) in enumerate(GROUPS):
            x = v.loc[model].xs(half, level="half")
            y = i + (j - 1) * 0.25
            b.plot([x.min(), x.max()], [y, y], color=colour, lw=0.8, alpha=0.45, zorder=2)
            b.plot(x, [y] * len(x), marker, color=colour, ms=3.4, mew=0, alpha=0.85, zorder=3)
    b.set_yticks(range(len(DOMAIN_MODELS)), list(DOMAIN_MODELS.values()))
    b.set_ylim(len(DOMAIN_MODELS) - 0.45, -0.55)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.axvline(0, color=fs.INK, lw=0.6, zorder=1)
    b.set_xticks(range(-5, 11, 5))
    b.set_xlabel("Bias (%)")
    names = ("earlier origin first", "later origin first", "all targets")
    fig.legend(handles=fs.key_handles([(k, n, c, m) for (_, k, c, m), n in zip(GROUPS, names, strict=True)], size=4.2), ncol=3, loc="outside upper center")
    fs.save(fig, out, "halves")


def check():
    text = (HERE.parent / "supplements.tex").read_text()
    assert epoch_table() in text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true")
    if ap.parse_args().tables:
        print(epoch_table())
    else:
        out = Path(os.environ.get("AUDIT_FIGURES", HERE.parent / "figures"))
        out.mkdir(parents=True, exist_ok=True)
        divided(out)
        halves(out)
