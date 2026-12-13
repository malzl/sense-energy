"""New composed figures for the 20-slide summary of the hospital forecasting deck.

ladder    scaled CRPS of all model families at one and 14 days, and the paired difference to
          Chronos-3 Large with 95% intervals (14-day date blocks)
inputs    change in scaled CRPS from each added input at one and two days, paired 95% intervals
extremes  import and one-day forecast errors on usual, hot and cold days, from the values that
          figures_weather_extremes.py of the main deck wrote (same panel, same intervals)

Writes the PDFs to figures/ and the slide values to summary_values.tex (macros \\Ex...).
Every number comes from the proper scorecard of the main study.
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

STUDY = ROOT / "results/experiments/hospital_forecast/main"
MAIN = HERE.parent / "hospital_forecasting_deck"
LADDER_2024 = ROOT / "results/experiments/hospital_forecast/mobility/input_ladder"
SPATIAL = ROOT / "results/papers/hospital_forecasting/revision"
SCORES = STUDY / "classic_benchmark/proper_scores"
WIDTH, HEIGHT = 145.6, 54.0
VALUES = {}
MINUS = "−"

#: Rows of the ladder, top to bottom: (family, model key, label).
LADDER = [
    ("Simple rules", "climatology", "Site climatology"),
    ("Simple rules", "weekly_persistence", "Weekly persistence"),
    ("Simple rules", "weekly_analog", "12-week weekday median"),
    ("Simple rules", "seasonal_sarima", "Seasonal ARIMA"),
    ("Simple rules", "seasonal_ema", "Seasonal average"),
    ("Trained models", "lear", "LEAR model"),
    ("Trained models", "lgb_q_load", "Tree-based model, meter only"),
    ("Trained models", "lgb_q_calendar", "Tree-based model with calendar"),
    ("Foundation models", "t0gamma_all_history", "T0-gamma"),
    ("Foundation models", "chronos2_c8192", "Chronos-2"),
    ("Foundation models", "timestral_c32768", "Timestral"),
    ("Foundation models", "chronos3_c32768", "Chronos-3 Base"),
    ("Foundation models", "large_c32768", "Chronos-3 Large"),
]
FAMILY_COLOUR = {
    "Simple rules": style.MID_GREY,
    "Trained models": style.TEAL,
    "Foundation models": style.BLUE,
}
REFERENCE = "large_c32768"
LABEL_COLOUR = {
    "Simple rules": style.ASH,
    "Trained models": style.TEXT_TEAL,
    "Foundation models": style.BLUE,
}


def value(name, text):
    assert name.isalpha(), name
    VALUES["Ex" + name] = text


def tex_signed(x, digits=1):
    x = round(float(x), digits) + 0.0
    return f"{x:+.{digits}f}".replace("-", "$-$")


def save(fig, name, title):
    fig.savefig(HERE / f"figures/{name}.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def ladder():
    scores = pd.read_csv(SCORES / "scores.csv").set_index(["model", "lead"])
    paired = pd.read_csv(SCORES / "paired.csv")
    paired = paired[paired.reference.eq(REFERENCE) & paired.metric.eq("site_ncrps")]
    paired = paired.set_index(["model", "lead"])

    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    left = fig.add_axes([0.255, 0.20, 0.33, 0.70])
    right = fig.add_axes([0.655, 0.20, 0.33, 0.70], sharey=left)
    n = len(LADDER)
    ys = list(range(n))[::-1]
    left.set_ylim(-0.6, n - 0.4)
    previous = None
    for y, (family, key, label) in zip(ys, LADDER, strict=True):
        colour = FAMILY_COLOUR[family]
        strong = key == REFERENCE
        one, fourteen = scores.loc[(key, 1), "site_ncrps"], scores.loc[(key, 14), "site_ncrps"]
        left.plot([one, fourteen], [y, y], color=style.STONE, lw=0.8, zorder=1)
        left.scatter(one, y, s=16, color=colour, zorder=3, edgecolor="none")
        left.scatter(fourteen, y, s=16, facecolor="white", edgecolor=colour, lw=0.9, zorder=3)
        fig.text(
            0.245,
            left.transData.transform((0, y))[1] / fig.bbox.height,
            label,
            ha="right",
            va="center",
            fontsize=6.2,
            color=style.CHARCOAL,
            weight="bold" if strong else "normal",
        )
        if family != previous:
            top = y + 0.5
            fig.text(
                0.008,
                left.transData.transform((0, top))[1] / fig.bbox.height - 0.004,
                family,
                ha="left",
                va="top",
                fontsize=6.2,
                weight="bold",
                color=LABEL_COLOUR[family],
            )
            if previous is not None:
                for ax in (left, right):
                    ax.axhline(top, color=style.STONE, lw=0.5, zorder=0)
            previous = family
        if key != REFERENCE:
            for lead, offset, filled in ((1, 0.17, True), (14, -0.17, False)):
                r = paired.loc[(key, lead)]
                right.plot([r.lo, r.hi], [y + offset] * 2, color=colour, lw=1.0, zorder=2)
                right.scatter(
                    r.change,
                    y + offset,
                    s=10,
                    zorder=3,
                    facecolor=colour if filled else "white",
                    edgecolor=colour,
                    lw=0.8,
                )
        else:
            right.text(0.15, y, "reference", va="center", fontsize=6.0, color=style.ASH)
    left.set_xlim(7.5, 21)
    left.set_xticks([8, 10, 12, 14, 16, 18, 20])
    left.set_yticks([])
    left.spines["left"].set_visible(False)
    left.set_xlabel("Site-scaled CRPS (%)")
    left.grid(axis="x")
    right.axvline(0, color=style.ASH, lw=0.6)
    right.set_xlim(-0.3, 13)
    right.set_xticks([0, 2, 4, 6, 8, 10, 12])
    right.tick_params(axis="y", left=False, labelleft=False)
    right.spines["left"].set_visible(False)
    right.set_xlabel("Difference to Chronos-3 Large (points)")
    right.grid(axis="x")
    fig.text(
        0.255, 0.985, "Score of each model (lower is better)", weight="bold", va="top", fontsize=6.9
    )
    fig.text(
        0.655, 0.985, "Paired difference with 95% interval", weight="bold", va="top", fontsize=6.9
    )
    handles = [
        Line2D([], [], marker="o", ls="none", color=style.CHARCOAL, ms=3.6, label="1 day ahead"),
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            markerfacecolor="white",
            color=style.CHARCOAL,
            ms=3.6,
            label="14 days ahead",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        ncol=2,
        fontsize=6.0,
        handletextpad=0.2,
    )
    save(fig, "ladder", "Scores of all model families at one and 14 days")

    for key, tag in (
        ("climatology", "Climate"),
        ("weekly_persistence", "Persist"),
        ("seasonal_ema", "Ema"),
        ("lear", "Lear"),
        ("lgb_q_calendar", "Tree"),
        ("lgb_q_load", "TreeLoad"),
        ("chronos2_c8192", "ChronosTwo"),
        ("timestral_c32768", "Timestral"),
        ("chronos3_c32768", "Base"),
        ("large_c32768", "Large"),
        ("last_reading", "Last"),
    ):
        for lead, word in ((1, "One"), (14, "Fourteen")):
            value(f"Crps{tag}{word}", f"{scores.loc[(key, lead), 'site_ncrps']:.1f}")
            if key != REFERENCE:
                r = paired.loc[(key, lead)]
                value(f"Gap{tag}{word}", f"{r.change:.1f}")
                value(f"Gap{tag}{word}Lo", f"{r.lo:.1f}")
                value(f"Gap{tag}{word}Hi", f"{r.hi:.1f}")
    for key, tag in (("chronos3_c32768", "Base"), ("timestral_c32768", "Timestral")):
        for lead, word in ((1, "One"), (14, "Fourteen")):
            r = paired.loc[(key, lead)]
            value(f"Gap{tag}{word}", f"{r.change:.2f}")
            value(f"Gap{tag}{word}Lo", tex_signed(r.lo, 2))
            value(f"Gap{tag}{word}Hi", tex_signed(r.hi, 2))
    for key, tag in (
        ("large_c32768", "Large"),
        ("chronos3_c32768", "Base"),
        ("lgb_q_calendar", "Tree"),
        ("weekly_persistence", "Persist"),
    ):
        for lead, word in ((1, "One"), (14, "Fourteen")):
            value(f"Cover{tag}{word}", f"{scores.loc[(key, lead), 'coverage80']:.1f}")
    for key, tag in (("seasonal_ema", "Ema"), ("lgb_q_calendar", "Tree")):
        one = scores.loc[(key, 1), "site_ncrps"]
        large = scores.loc[(REFERENCE, 1), "site_ncrps"]
        value(f"Cut{tag}One", f"{100 * (1 - large / one):.0f}")


def main_values(name):
    """Macros of a value file of the main deck, as floats where they are numbers."""
    out = {}
    for key, text in re.findall(
        r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", (MAIN / name).read_text()
    ):
        text = text.replace("$-$", "-").replace(",", "")
        try:
            out[key] = float(text)
        except ValueError:
            out[key] = text
    return out


def inputs():
    m = main_values("main_inputs_values.tex")
    ladder24 = (
        pd.read_csv(LADDER_2024 / "paired.csv")
        .query("sample == 'all' and metric == 'site_ncrps'")
        .set_index(["lead", "model", "reference"])
    )
    near = (
        pd.read_csv(SPATIAL / "spatial_forecast_changes.csv")
        .query("model == 'gp_matched_shrink' and reference == 'own' and metric == 'site_ncrps'")
        .set_index("lead")
    )
    rows = []  # label, what it was added to, test, {lead: (change, lo, hi)}
    rows.append(
        (
            "Calendar",
            "added to the tree-based model, meter only",
            "Main test",
            {
                lead: (m[f"InCal{w}"], m[f"InCal{w}Lo"], m[f"InCal{w}Hi"])
                for lead, w in ((1, "One"), (2, "Two"))
            },
        )
    )
    rows.append(
        (
            "Temperature forecast",
            "added to the tree-based model with calendar",
            "Main test",
            {
                lead: (m[f"InTemp{w}"], m[f"InTemp{w}Lo"], m[f"InTemp{w}Hi"])
                for lead, w in ((1, "One"), (2, "Two"))
            },
        )
    )
    for label, model in (("Site visits", "weather_visits"), ("Road traffic", "weather_roads")):
        rows.append(
            (
                label,
                "added to the tree-based model with calendar and weather",
                "Nov.–Dec. 2024",
                {
                    lead: tuple(ladder24.loc[(lead, model, "weather"), ["change", "lo", "hi"]])
                    for lead in (1, 2)
                },
            )
        )
    rows.append(
        (
            "Nearby meters (kriging)",
            "added to Chronos-2 with the site's own recent change",
            "Main test",
            {lead: tuple(near.loc[lead, ["change", "lo", "hi"]]) for lead in (1, 2)},
        )
    )

    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    ax = fig.add_axes([0.53, 0.20, 0.45, 0.70])
    n = len(rows)
    ax.set_ylim(n - 0.5, -0.5)
    for y, (label, added, test, by_lead) in enumerate(rows):
        fy = ax.transData.transform((0, y))[1] / fig.bbox.height
        fig.text(0.005, fy + 0.025, label, va="center", fontsize=6.6, weight="bold")
        fig.text(0.005, fy - 0.035, added, va="center", fontsize=5.9, color=style.ASH)
        fig.text(0.405, fy, test, va="center", fontsize=5.9, color=style.ASH)
        for lead, dy, colour, marker in (
            (1, -0.13, style.BLUE, "o"),
            (2, 0.13, style.TEXT_ORANGE, "s"),
        ):
            c, lo, hi = by_lead[lead]
            ax.plot([lo, hi], [y + dy] * 2, color=colour, lw=1.0)
            ax.scatter(c, y + dy, s=11, color=colour, marker=marker, zorder=3)
            VALUES_ROW[(label, lead)] = (c, lo, hi)
        if y:
            ax.axhline(y - 0.5, color=style.STONE, lw=0.5)
    ax.axvline(0, color=style.ASH, lw=0.6)
    ax.set_xlim(-0.65, 0.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_xlabel("Change in site-scaled CRPS (points); below zero: better")
    fig.text(0.005, 0.985, "Input", weight="bold", va="top", fontsize=6.9)
    fig.text(0.405, 0.985, "Test", weight="bold", va="top", fontsize=6.9)
    fig.text(0.53, 0.985, "Change with 95% interval", weight="bold", va="top", fontsize=6.9)
    handles = [
        Line2D([], [], marker="o", ls="-", lw=1.0, color=style.BLUE, ms=3.4, label="1 day ahead"),
        Line2D(
            [],
            [],
            marker="s",
            ls="-",
            lw=1.0,
            color=style.TEXT_ORANGE,
            ms=3.4,
            label="2 days ahead",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        ncol=2,
        fontsize=6.0,
        handletextpad=0.3,
    )
    save(fig, "inputs_summary", "Change in score from each added input")
    for (label, lead), (c, lo, hi) in VALUES_ROW.items():
        tag = {
            "Calendar": "Cal",
            "Temperature forecast": "Temp",
            "Site visits": "Visit",
            "Road traffic": "Road",
            "Nearby meters (kriging)": "Near",
        }[label]
        word = {1: "One", 2: "Two"}[lead]
        digits = 3 if tag == "Near" else 2
        value(f"In{tag}{word}", tex_signed(c, digits))
        value(f"In{tag}{word}Lo", tex_signed(lo, digits))
        value(f"In{tag}{word}Hi", tex_signed(hi, digits))


VALUES_ROW = {}


def extremes():
    w = main_values("weather_extremes_values.tex")
    classes = [
        ("Usual", "Usual days\n(5 to 18 °C)"),
        ("Hot", "Hot days\n(18 °C or more)"),
        ("Cold", "Cold days\n(5 °C or less)"),
    ]
    models = [
        ("Tree", "Tree-based model with calendar", style.MID_GREY, "s"),
        ("Wtree", "Tree-based model with calendar and temperature", style.TEAL, "D"),
        ("Large", "Chronos-3 Large, no weather input", style.ORANGE, "o"),
    ]

    def key(cls, what):
        return f"WxColdUsual{what}" if cls == "Usual" else f"Wx{cls}{what}"

    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    rise = fig.add_axes([0.13, 0.24, 0.22, 0.62])
    bias = fig.add_axes([0.415, 0.24, 0.27, 0.62], sharey=rise)
    crps = fig.add_axes([0.745, 0.24, 0.24, 0.62], sharey=rise)
    ys = {"Usual": 2, "Hot": 1, "Cold": 0}
    rise.set_ylim(-0.55, 2.55)
    for cls, label in classes:
        y = ys[cls]
        r, lo, hi = (w[key(cls, f"Rise{x}")] for x in ("", "Lo", "Hi"))
        rise.plot([lo, hi], [y, y], color=style.CHARCOAL, lw=1.0)
        rise.scatter(r, y, s=14, color=style.CHARCOAL, zorder=3)
        rise.text(hi + 0.4, y, f"{r:+.1f}%".replace("-", MINUS), va="center", fontsize=6.0)
        fig.text(
            0.122,
            rise.transData.transform((0, y))[1] / fig.bbox.height,
            label,
            ha="right",
            va="center",
            fontsize=6.2,
            linespacing=1.1,
        )
        for k, (m, _, colour, marker) in enumerate(models):
            dy = 0.22 * (1 - k)
            b, blo, bhi = (w[key(cls, f"Bias{m}One{x}")] for x in ("", "Lo", "Hi"))
            bias.plot([blo, bhi], [y + dy] * 2, color=colour, lw=1.0)
            bias.scatter(b, y + dy, s=11, color=colour, marker=marker, zorder=3)
            c = w[key(cls, f"Crps{m}One")]
            crps.barh(y + dy, c, height=0.2, color=colour)
            crps.text(c + 0.15, y + dy, f"{c:.1f}", va="center", fontsize=5.6, color=style.ASH)
    rise.set_yticks([])
    for ax in (rise, bias, crps):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.grid(axis="x")
    for ax in (rise, bias):
        ax.axvline(0, color=style.ASH, lw=0.6)
    rise.set_xlim(-7, 13)
    rise.set_xlabel("Change against usual import (%)")
    bias.set_xlim(-5, 11)
    bias.set_xlabel("Reading minus median forecast (%)")
    crps.set_xlim(0, 15)
    crps.set_xlabel("Site-scaled CRPS (%)")
    fig.text(0.13, 0.985, "Import, median site", weight="bold", va="top", fontsize=6.9)
    fig.text(0.415, 0.985, "Forecast error, one day ahead", weight="bold", va="top", fontsize=6.9)
    fig.text(0.745, 0.985, "Score, one day ahead", weight="bold", va="top", fontsize=6.9)
    fig.text(0.415, 0.905, "> 0: forecast too low", va="top", fontsize=5.8, color=style.ASH)
    handles = [
        Line2D([], [], marker=mk, ls="none", color=c, ms=3.4, label=lab) for _, lab, c, mk in models
    ]
    fig.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.10, 0.0),
        ncol=3,
        fontsize=6.0,
        handletextpad=0.2,
        columnspacing=1.4,
    )
    save(fig, "extremes", "Import and forecast errors on usual, hot and cold days")


def write_values():
    lines = ["% Written by figures_summary.py; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(VALUES.items())]
    (HERE / "summary_values.tex").write_text("\n".join(lines) + "\n")
    print("wrote summary_values.tex with", len(VALUES), "values")


if __name__ == "__main__":
    ladder()
    inputs()
    extremes()
    write_values()
