"""Figures for fine-tuning the Chronos-2 foundation model on the sites' past readings.

finetune_explain  a: the readings used for the fit, for the choice of the checkpoint and for the
                  test; b: validation loss by training step for the two learning rates
finetune_results  a: site-scaled CRPS by lead for Chronos-2 without and with fine-tuning and for
                  Chronos-3 Large; b: fine-tuned minus zero-shot Chronos-2 with the same history,
                  paired 95% intervals (14-day date blocks)

Values in finetune_values.tex (macros \\Ft...). Numbers come from
code/scripts/hospital_forecast/chronos2_finetune.py (results in main/chronos2_finetune/).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_explain_benchmark as fx  # noqa: E402

style = fx.style
RESULTS = fx.STUDY / "chronos2_finetune"
VALUES = {}
LEADS = [1, 2, 3, 7, 14]
WORDS = {1: "One", 2: "Two", 3: "Three", 7: "Seven", 14: "Fourteen"}
ZERO, TUNED, LARGE, SHORT = style.ASH, style.PURPLE, style.TEXT_ORANGE, style.MID_GREY
SLOW, FAST = style.PURPLE, style.TEXT_TEAL
MODELS = [
    ("chronos2_c672", "Chronos-2, zero-shot, 2 weeks of history", SHORT, (0, (2, 1.2))),
    ("chronos2_zeroshot_c2048", "Chronos-2, zero-shot, 6 weeks", ZERO, "-"),
    ("chronos2_finetuned_c2048", "Chronos-2, fine-tuned, 6 weeks", TUNED, "-"),
    ("large_c32768", "Chronos-3 Large, zero-shot, 683 days", LARGE, "-"),
]


def value(name, text):
    assert name.isalpha(), name
    VALUES["Ft" + name] = text


def tex_signed(x, digits=2):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def explain():
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    utc = pd.to_datetime
    cut = utc(protocol["cut_utc"])
    train_end = utc(protocol["training_end_utc"])
    fig = fx.new_figure()

    # a: which readings serve which purpose
    ax = fig.add_axes([0.035, 0.30, 0.43, 0.50])
    rows = [
        ("Fit", utc("2022-12-07"), train_end, SLOW),
        ("Checkpoint choice", train_end, cut, FAST),
        ("Test targets", utc("2025-06-01"), utc("2026-05-08"), LARGE),
    ]
    for y, (label, start, end, colour) in enumerate(rows):
        ax.barh(y, end - start, left=start, height=0.42, color=colour, alpha=0.85)
        if label == "Checkpoint choice":
            ax.text(start - pd.Timedelta(days=12), y, label, fontsize=6.0, va="center", ha="right")
        else:
            ax.text(start, y - 0.36, label, fontsize=6.0, va="bottom", ha="left")
    ax.axvline(cut, color=style.CHARCOAL, lw=0.7, ls=(0, (2, 1.5)))
    ax.text(
        cut,
        -0.95,
        "Weights fixed\n18 May 2025",
        fontsize=5.6,
        ha="center",
        va="bottom",
        color=style.CHARCOAL,
    )
    ax.set_ylim(2.6, -1.1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(utc("2022-11-01"), utc("2026-06-15"))
    fx.heading(fig, 0.005, "a   Readings of the 77 sites")
    fx.note(
        fig,
        0.035,
        0.17,
        "Fit: random 14-day targets with 6 weeks of history before each.\n"
        "Checkpoint choice: 4 periods of 14 days for each site, ending\n"
        "0 to 21 days before the weights were fixed.",
    )

    # b: validation loss by step
    ax = fig.add_axes([0.585, 0.30, 0.395, 0.55])
    slow = pd.read_csv(RESULTS / "training_log.csv")
    slow = slow[slow.eval_loss.notna()][["step", "eval_loss"]]
    fast = pd.read_csv(RESULTS / "training_log_rate1e-05_aborted.csv")
    fast = fast[fast.eval_loss.notna()][["step", "eval_loss"]]
    start = float(slow.query("step == 0").eval_loss.iloc[0])
    ax.axhline(start, color=ZERO, lw=0.7, ls=(0, (2, 1.5)))
    right = max(int(slow.step.max()), int(fast.step.max())) + 30
    ax.text(right, start, "zero-shot", fontsize=5.6, color=ZERO, ha="right", va="bottom")
    last = int(protocol.get("steps_run") or slow.step.max())
    ax.plot(
        slow.step,
        slow.eval_loss,
        color=SLOW,
        lw=1.0,
        marker="o",
        ms=2.4,
        label=f"Rate $10^{{-6}}$ ({last} steps)",
    )
    ax.plot(
        fast.step,
        fast.eval_loss,
        color=FAST,
        lw=1.0,
        marker="o",
        ms=2.4,
        label=f"Rate $10^{{-5}}$ ({int(fast.step.max())} steps)",
    )
    best = int(protocol["best_step"])
    kept = float(slow.query("step == @best").eval_loss.iloc[0])
    ax.scatter([best], [kept], s=34, facecolor="none", edgecolor=style.CHARCOAL, lw=0.8, zorder=4)
    ax.annotate(
        "kept",
        (best, kept),
        xytext=(0, 6),
        textcoords="offset points",
        fontsize=5.6,
        ha="center",
        va="bottom",
    )
    ax.set_xlim(-30, right)
    ax.set_xlabel("Training step (32 series each)")
    ax.set_ylabel("Validation loss")
    ax.grid(axis="y")
    fx.heading(fig, 0.53, "b   Loss on the checkpoint periods; lower is better")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.02, -0.25),
        ncol=2,
        fontsize=5.8,
        handlelength=1.6,
        frameon=False,
    )
    fx.save(fig, "finetune_explain", "Fine-tuning Chronos-2: data and validation loss")

    value("Cut", "18 May 2025")
    value("TrainEnd", f"{train_end:%-d %B %Y}")
    value("Steps", f"{protocol['steps']:,}")
    value("BestStep", f"{best}")
    value("ZeroLoss", f"{start:.3f}")
    value("KeptLoss", f"{kept:.3f}")
    value("KeptLossPct", f"{100 * (kept / start - 1):.1f}".replace("-", "$-$"))
    value("FastPeak", f"{fast.eval_loss.max():.2f}")
    value("FitHours", f"{protocol['fit_hours']:.1f}")
    value("StepsRun", f"{last}")


def results():
    scores = pd.read_csv(RESULTS / "scores.csv").set_index(["lead", "model"])
    paired = pd.read_csv(RESULTS / "paired.csv").set_index(["lead", "model", "reference", "metric"])
    fig = fx.new_figure()

    # a: score by lead
    ax = fig.add_axes([0.06, 0.30, 0.40, 0.55])
    x = np.arange(len(LEADS))
    for name, label, colour, dash in MODELS:
        y = [scores.loc[(lead, name), "site_ncrps"] for lead in LEADS]
        ax.plot(x, y, color=colour, ls=dash, lw=1.1, marker="o", ms=2.6, label=label)
    ax.set_xticks(x, [f"{lead}" for lead in LEADS])
    ax.set_xlabel("Lead (days)")
    ax.set_ylabel("Site-scaled CRPS (%)")
    ax.grid(axis="y")
    fx.heading(fig, 0.005, "a   Score by lead; lower is better")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.13, -0.27),
        ncol=2,
        fontsize=5.8,
        handlelength=1.8,
        frameon=False,
        columnspacing=1.0,
    )

    # b: paired change against the zero-shot model with the same history
    ax = fig.add_axes([0.60, 0.30, 0.37, 0.55])
    for i, lead in enumerate(LEADS):
        r = paired.loc[(lead, "chronos2_finetuned_c2048", "chronos2_zeroshot_c2048", "site_ncrps")]
        ax.plot([r.lo, r.hi], [i, i], color=TUNED, lw=1.0)
        ax.scatter(r.change, i, s=10, color=TUNED, zorder=3)
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.set_yticks(range(len(LEADS)), [f"{lead} day" + ("s" if lead > 1 else "") for lead in LEADS])
    ax.set_ylim(len(LEADS) - 0.5, -0.5)
    ax.grid(axis="x")
    ax.set_xlabel("Change in site-scaled CRPS (points)")
    fx.heading(fig, 0.53, "b   Fine-tuned minus zero-shot Chronos-2, 6 weeks")
    fx.note(fig, 0.60, 0.905, "paired 95% intervals; below zero: fine-tuning helped")
    fx.save(fig, "finetune_results", "Fine-tuned against zero-shot Chronos-2")

    for lead in LEADS:
        w = WORDS[lead]
        for name, tag in (
            ("chronos2_finetuned_c2048", "Tuned"),
            ("chronos2_zeroshot_c2048", "Zero"),
            ("chronos2_c8192", "Long"),
            ("chronos2_c672", "Short"),
            ("large_c32768", "Large"),
        ):
            value(f"{tag}{w}", f"{scores.loc[(lead, name), 'site_ncrps']:.2f}")
            value(f"{tag}Cover{w}", f"{scores.loc[(lead, name), 'coverage80']:.1f}")
        for name, ref, tag in (
            ("chronos2_finetuned_c2048", "chronos2_zeroshot_c2048", "Gain"),
            ("chronos2_finetuned_c2048", "large_c32768", "VsLarge"),
            ("chronos2_c8192", "chronos2_zeroshot_c2048", "LongVsZero"),
            ("chronos2_finetuned_c2048", "chronos2_c8192", "VsLong"),
        ):
            r = paired.loc[(lead, name, ref, "site_ncrps")]
            value(f"{tag}{w}", tex_signed(r.change))
            value(f"{tag}{w}Lo", tex_signed(r.lo))
            value(f"{tag}{w}Hi", tex_signed(r.hi))
            pct = 100 * r.change / scores.loc[(lead, ref), "site_ncrps"]
            value(f"{tag}{w}Pct", f"{abs(pct):.1f}")
        r = paired.loc[(lead, "chronos2_finetuned_c2048", "chronos2_zeroshot_c2048", "site_nmae")]
        value(f"MaeGain{w}", tex_signed(r.change))
        value(f"MaeGain{w}Lo", tex_signed(r.lo))
        value(f"MaeGain{w}Hi", tex_signed(r.hi))
        gap = (
            scores.loc[(lead, "chronos2_zeroshot_c2048"), "site_ncrps"]
            - scores.loc[(lead, "large_c32768"), "site_ncrps"]
        )
        gain = -paired.loc[
            (lead, "chronos2_finetuned_c2048", "chronos2_zeroshot_c2048", "site_ncrps")
        ].change
        value(f"GapClosed{w}", f"{100 * gain / gap:.0f}")


def write_values():
    lines = ["% Written by figures_finetune.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "finetune_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote finetune_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    if (RESULTS / "protocol.json").exists():
        explain()
    if (RESULTS / "scores.csv").exists():
        results()
    write_values()
