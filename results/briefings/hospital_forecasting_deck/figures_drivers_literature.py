"""Explainer from the literature: where hospital electricity goes, and why plant schedules shape
the day and the week (drivers study, 2026-12-09).

Left: end-use shares of hospital electricity in three published audits (no project data):
  UK review   Morgenstern, Raslan and Ruyssevelt (2016), ten UK audit studies: about two-thirds
              "local" use (lighting, IT and medical equipment, catering), one-third building
              services (cooling, ventilation, medical gases, lifts), not split further.
  US site A   NREL (2014), Massachusetts General Hospital, Gray Building, metered electricity:
              lighting, plug and other loads 46%, fans 27%, chiller plant 23%, lifts 2%,
              imaging 1% (shares derived from the published end-use table; they sum to 99%, so
              the bar shows them scaled to 100%).
  US site B   NREL (2014), SUNY Upstate East Wing, monitored loads only (plug loads excluded):
              fans 45%, lighting 20%, chillers 19%, pumps 10%, imaging 6%.
Right: modelled electricity and heat of one conventional operating theatre, MWh a year
(Eames et al. 2025, cited in NHS England NETB 2026/1): ventilation at full power all year,
with evening setback, and with evening and weekend setback.

Writes figures/drivers_literature.pdf; the plotted numbers go to
results/experiments/drivers/literature/figure_literature.csv.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

WIDTH, HEIGHT = 145.6, 52.6
OUT = ROOT / "results/experiments/drivers/literature"

# (source label, [(end use, share in %)]); end uses in a fixed order.
END_USES = [
    "Lighting and equipment",
    "Fans and pumps",
    "Cooling",
    "Imaging and lifts",
    "Building services, not split",
]
COLORS = {
    "Lighting and equipment": style.BLUE,
    "Fans and pumps": style.TEAL,
    "Cooling": style.LIGHT_BLUE,
    "Imaging and lifts": style.PURPLE,
    "Building services, not split": style.STONE,
}
AUDITS = [
    ("UK review of\n10 audits", {"Lighting and equipment": 67, "Building services, not split": 33}),
    (
        "US hospital A\n(metered)",
        {"Lighting and equipment": 46, "Fans and pumps": 27, "Cooling": 23, "Imaging and lifts": 3},
    ),
    (
        "US hospital B\n(no plug loads)",
        {"Lighting and equipment": 20, "Fans and pumps": 55, "Cooling": 19, "Imaging and lifts": 6},
    ),
]
THEATRE = [
    ("Full power\nall year", 357),
    ("Evening\nsetback", 225),
    ("Evening and\nweekend setback", 104),
]


def main():
    style.setup()
    fig = plt.figure(figsize=(WIDTH * style.MM, HEIGHT * style.MM))
    fig.text(
        0.0,
        0.975,
        "Share of hospital electricity by end use, %",
        weight="bold",
        va="top",
        fontsize=6.9,
    )
    fig.text(
        0.665, 0.975, "One theatre, energy in MWh a year", weight="bold", va="top", fontsize=6.9
    )
    rows = []

    ax = fig.add_axes([0.135, 0.36, 0.45, 0.5])
    for i, (label, shares) in enumerate(AUDITS):
        left = 0
        for use in END_USES:
            width = 100 * shares.get(use, 0) / sum(shares.values())
            if not width:
                continue
            ax.barh(
                i,
                width,
                left=left,
                height=0.62,
                color=COLORS[use],
                edgecolor="white",
                linewidth=0.6,
            )
            rows.append(
                dict(panel="end uses", source=label.replace("\n", " "), item=use, value=width)
            )
            left += width
    ax.set_yticks(range(len(AUDITS)), [a[0] for a in AUDITS])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[u]) for u in END_USES]
    fig.legend(
        handles,
        [u.lower().capitalize() for u in END_USES],
        loc="upper center",
        bbox_to_anchor=(0.36, 0.2),
        ncol=3,
        frameon=False,
        fontsize=6.0,
        handlelength=1.2,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    ax2 = fig.add_axes([0.7, 0.36, 0.28, 0.5])
    for i, (label, mwh) in enumerate(THEATRE):
        ax2.bar(i, mwh, width=0.6, color=style.TEAL if i == 0 else style.LIGHT_BLUE)
        rows.append(
            dict(
                panel="theatre",
                source="Eames et al. 2025",
                item=label.replace("\n", " "),
                value=mwh,
            )
        )
    ax2.set_xticks(range(len(THEATRE)), [t[0] for t in THEATRE], fontsize=5.8)
    ax2.set_ylim(0, 400)
    ax2.set_yticks([0, 100, 200, 300, 400])
    ax2.grid(axis="y")
    ax2.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(
        HERE / "figures/drivers_literature.pdf",
        metadata={
            "Title": "Hospital electricity end uses and theatre setback",
            "CreationDate": None,
        },
    )
    plt.close(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "figure_literature.csv", index=False)
    print("wrote figures/drivers_literature.pdf")


if __name__ == "__main__":
    main()
