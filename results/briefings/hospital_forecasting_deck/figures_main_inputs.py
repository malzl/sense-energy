"""Compare input sets by forecast lead on the main scheduled hospital test panel."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/experiments/hospital_forecast/main/horizons"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

LEADS = [1, 2, 3, 7, 14]


def load_scores():
    scores = pd.read_csv(SOURCE / "site_scores.csv").query("group == 'scheduled'")
    scores = scores.loc[scores.model.isin(["lgb_q_load", "lgb_q_calendar", "lgb_q_weather"])]
    assert scores.rows.eq(239703).all() and scores.sites.eq(77).all() and scores.dates.eq(69).all()
    scores = scores.set_index(["lead", "model"]).site_ncrps
    contrasts = pd.read_csv(SOURCE / "site_paired.csv").query(
        "metric == 'site_ncrps' and lead == reference_lead"
    )
    return scores, contrasts.set_index(["lead", "model", "reference_model"])


def draw(scores, contrasts, name, title, columns, change, limits, ticks):
    """Scores of two tree models by lead (table) and their paired change (forest)."""
    model, base, label, color, marker = change
    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    axes_y, axes_h = 0.21, 0.55
    table = fig.add_axes([0.0, axes_y, 0.48, axes_h])
    forest = fig.add_axes([0.56, axes_y, 0.415, axes_h])
    fig.text(0.005, 0.96, "Scaled CRPS (%)", va="top", fontsize=7.0, fontweight="bold")
    fig.text(
        0.56, 0.96, f"{label}: change in scaled CRPS", va="top", fontsize=7.0, fontweight="bold"
    )
    table.set(xlim=(0, 0.48), ylim=(4.5, -0.5))
    table.axis("off")
    fig.text(0.006, 0.815, "Lead", fontsize=6.4, va="center")
    for x, (_, heading) in zip((0.22, 0.38), columns, strict=True):
        fig.text(x, 0.815, heading, fontsize=6.4, va="center", ha="center")
    for row, lead in enumerate(LEADS):
        table.text(0.006, row, f"{lead} day" if lead == 1 else f"{lead} days", va="center")
        for x, (key, _) in zip((0.22, 0.38), columns, strict=True):
            value = scores.get((lead, key))
            table.text(
                x,
                row,
                "–" if value is None else f"{value:.2f}",
                va="center",
                ha="center",
                color=style.ASH if value is None else style.CHARCOAL,
            )
        if (lead, model) not in scores.index:
            forest.text(
                limits[0] + 0.01,
                row,
                "not tested at this lead",
                va="center",
                fontsize=6.0,
                color=style.ASH,
            )
            continue
        result = contrasts.loc[(lead, model, base)]
        assert result.blocks == 25 and result.bootstrap_draws == 999
        forest.plot(
            [result.lo, result.hi], [row] * 2, color=color, linewidth=1.0, solid_capstyle="round"
        )
        forest.plot(result.change_pp, row, marker=marker, color=color, markersize=3)
    forest.axvline(0, linewidth=0.65, linestyle=(0, (2, 2)), color=style.ASH, zorder=0)
    forest.set(
        xlim=limits,
        ylim=(4.5, -0.5),
        xticks=ticks,
        yticks=[],
        xlabel="Percentage points (negative is better)",
    )
    forest.spines["left"].set_visible(False)
    fig.text(
        0.005,
        0.095,
        "Lower scores are better. Bars show paired 95% intervals\n"
        "from 999 draws of 14-day date blocks.",
        color=style.ASH,
        fontsize=6.2,
        va="center",
    )
    output = HERE / "figures" / f"{name}.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def main():
    scores, contrasts = load_scores()
    draw(
        scores,
        contrasts,
        "calendar_inputs",
        "Calendar inputs in the tree model at five leads",
        [("lgb_q_load", "Meter only"), ("lgb_q_calendar", "Meter and calendar")],
        ("lgb_q_calendar", "lgb_q_load", "Add calendar", style.BLUE, "o"),
        (-0.62, 0.045),
        [-0.6, -0.4, -0.2, 0],
    )
    draw(
        scores,
        contrasts,
        "weather_inputs",
        "Temperature forecast in the tree model",
        [("lgb_q_calendar", "Meter and calendar"), ("lgb_q_weather", "Add temperature")],
        ("lgb_q_weather", "lgb_q_calendar", "Add temperature", style.TEXT_ORANGE, "s"),
        (-0.62, 0.045),
        [-0.6, -0.4, -0.2, 0],
    )
    rows = []
    for lead in LEADS:
        for model, base, tag in (
            ("lgb_q_calendar", "lgb_q_load", "Cal"),
            ("lgb_q_weather", "lgb_q_calendar", "Temp"),
        ):
            if (lead, model) in scores.index:
                r = contrasts.loc[(lead, model, base)]
                rows.append((tag, lead, r.change_pp, r.lo, r.hi))
    words = {1: "One", 2: "Two", 3: "Three", 7: "Seven", 14: "Fourteen"}
    text = ""
    for tag, lead, change, lo, hi in rows:
        for suffix, x in (("", change), ("Lo", lo), ("Hi", hi)):
            text += f"\\newcommand{{\\In{tag}{words[lead]}{suffix}}}{{{x:.2f}}}\n".replace(
                "-", "$-$"
            )
    (HERE / "main_inputs_values.tex").write_text(text)


if __name__ == "__main__":
    main()
