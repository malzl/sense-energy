"""Draw the full Chronos benchmark and the monthly history-length check from aggregate scores."""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from horizon_design import LEADS
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, NullLocator
from windows import OUT, ROOT

sys.path.insert(0, str(ROOT / "results/papers/hospital_forecasting/figures"))
from figure_style import configure  # noqa: E402


def matched_benchmark():
    fig, panels = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.11, right=0.975, top=0.87, bottom=0.17, wspace=0.14, hspace=0.26)
    colors = {"chronos2_load": "#715648", "chronos3_base_c672": "#216780"}
    for column, (study, title) in enumerate(
        [("main", "Main study · 77 sites"), ("mobility", "Linked 2024 study · 31 sites")]
    ):
        folder = OUT / study / "chronos3"
        scores = pd.read_csv(folder / "scores.csv")
        paired = pd.read_csv(folder / "paired.csv")
        changes = paired.query(
            "metric == 'site_ncrps' and model == 'chronos3_base_c672' and reference == 'chronos2_load'"
        ).sort_values("lead")
        if tuple(changes.lead) != LEADS:
            raise ValueError(f"{study} has an incomplete matched comparison")
        upper, lower = panels[:, column]
        upper.set_title(title, loc="left", fontsize=9, pad=10)
        upper.axhline(0, ls="--", color="#777C78", lw=0.8)
        upper.errorbar(
            changes.lead,
            changes.change,
            yerr=[changes.change - changes.lo, changes.hi - changes.change],
            fmt="o",
            ms=4.2,
            lw=1.5,
            capsize=3,
            color=colors["chronos3_base_c672"],
        )
        lower.axhline(80, ls="--", color="#777C78", lw=0.8)
        for model, label, marker in [
            ("chronos2_load", "Chronos-2", "s"),
            ("chronos3_base_c672", "Chronos-3 Base", "o"),
        ]:
            model_scores = scores.loc[scores.model.eq(model)].sort_values("lead")
            lower.plot(
                model_scores.lead,
                model_scores.coverage80,
                marker=marker,
                color=colors[model],
                lw=1.3,
                ms=3.8,
                label=label,
            )
        lower.set_xlabel("Lead time (days)")
        for ax in (lower, upper):
            ax.set_xscale("log")
            ax.set_xlim(0.82, 17)
            ax.xaxis.set_major_locator(FixedLocator(LEADS))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticks(LEADS, [str(h) for h in LEADS])
            ax.grid(axis="y", color="#DBDEDA", lw=0.4)
    panels[0, 0].set_ylabel("Chronos-3 minus Chronos-2\nscaled CRPS (percentage points)")
    panels[1, 0].set_ylabel("Readings inside the\n80% forecast interval (%)")
    panels[1, 0].legend(loc="upper left", fontsize=7.5)
    fig.suptitle(
        "Hospital electricity forecasts from 14 days of meter history",
        x=0.11,
        y=0.97,
        ha="left",
        fontsize=11,
    )
    fig.text(
        0.11,
        0.045,
        "A negative score change favours Chronos-3. Bars show paired 95% "
        "intervals from 14-day date blocks.",
        fontsize=7.3,
    )
    return fig


def context_check():
    fig, (score, coverage) = plt.subplots(1, 2, figsize=(7.1, 4.65), sharey=True)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.76, bottom=0.25, wspace=0.17)
    directory = OUT / "main/chronos3/context_check"
    labels = []
    for lead, folder in [(1, directory), (14, directory / "d14")]:
        scores = pd.read_csv(folder / "scores.csv").set_index("arm")
        changes = pd.read_csv(folder / "paired.csv").query("metric == 'site_ncrps'")
        for family, limit in [("chronos2", 8192), ("chronos3", 32768)]:
            short, long = f"{family}_c672", f"{family}_c{limit}"
            (row,) = changes.loc[changes.model.eq(long) & changes.reference.eq(short)].itertuples()
            y = len(labels)
            label = "Chronos-2" if family == "chronos2" else "Chronos-3"
            labels.append(f"{label} · {lead} day" + ("s" if lead > 1 else ""))
            score.errorbar(
                row.change,
                y,
                xerr=[[row.change - row.lo], [row.hi - row.change]],
                fmt="o",
                color="#216780",
                ms=5,
                capsize=3,
            )
            old, new = scores.loc[[short, long], "coverage80"]
            coverage.plot([old, new], [y, y], color="#ACB9BC", lw=1.3, zorder=1)
            coverage.plot(
                old,
                y,
                "o",
                ms=5,
                markerfacecolor="white",
                markeredgecolor="#715648",
                label="14 days of history" if y == 0 else None,
            )
            coverage.plot(
                new, y, "o", ms=5, color="#216780", label="Model maximum" if y == 0 else None
            )
    score.axvline(0, color="#777C78", lw=0.8, ls="--")
    coverage.axvline(80, color="#777C78", lw=0.8, ls="--")
    score.set(
        yticks=range(4),
        yticklabels=labels,
        ylim=(3.6, -0.6),
        xlabel="Change in scaled CRPS\n(percentage points)",
    )
    score.set_title("Maximum minus 14 days of history", loc="left")
    coverage.set_title("Central 80% interval", loc="left")
    coverage.set_xlabel("Readings inside interval (%)")
    coverage.legend(loc="upper left", bbox_to_anchor=(-0.03, -0.14), fontsize=7.3)
    for ax in (score, coverage):
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#DBDEDA", lw=0.4)
    fig.suptitle(
        "How much does a longer meter history help?", x=0.07, y=0.96, ha="left", fontsize=11
    )
    fig.text(
        0.07,
        0.87,
        "First scheduled date in each month · 12 dates · 77 sites · 41,603 readings",
        fontsize=8.5,
    )
    fig.text(
        0.07,
        0.065,
        "The model maximum is 8,192 half-hours for Chronos-2 and 32,768 for "
        "Chronos-3 Base.\nNegative score changes favour longer history. Bars show paired "
        "95% intervals across 12 date blocks.",
        fontsize=7.3,
    )
    return fig


def main():
    configure()
    destination = ROOT / "results/reports/hospital_forecast/chronos3_benchmark.pdf"
    figures = [matched_benchmark(), context_check()]
    with PdfPages(
        destination,
        metadata={"Title": "Chronos-3 hospital forecast benchmark", "CreationDate": None},
    ) as pdf:
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
