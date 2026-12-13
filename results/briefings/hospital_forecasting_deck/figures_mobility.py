"""Draw the example hospital's visits and the held-out trust profile forecast errors."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "results/papers/hospital_forecasting/revision"
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

ATTRIBUTION = (
    "This product contains data provided by The Oxford Partnership. Other than providing "
    "certain data sets, The Oxford Partnership has not been involved in the development of "
    "this product and accepts no responsibility whatsoever for the accuracy, completeness "
    "or reliability of this product, nor for any advice contained within it or for the "
    "use or reliance any reader may give to it."
)


def main():
    weekday = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    atlas = pd.read_csv(SOURCE / "activity_atlas_data.csv")
    visits = atlas.query("panel == 'e' and series == 'Weekday profile'").set_index("weekday")
    visits = visits.loc[weekday]
    assert visits.days.sum() == 275

    summary = pd.read_csv(SOURCE / "mobility_profile_summary.csv")
    test = summary.query(
        "sample == 'Nov-Dec 2024' and window == 'daytime' and kind == 'paired_mae'"
    ).set_index("model")
    assert test.sites.eq(31).all() and test.trusts.eq(15).all()
    errors = [
        test.loc["visits", "reference_score"],
        test.loc["visits", "score"],
        test.loc["meter", "score"],
        test.loc["meter_visits", "score"],
    ]

    style.setup()
    fig = plt.figure(figsize=(145.6 * style.MM, 53 * style.MM))
    for x, label in [
        (0.01, "Daily visits at one day hospital"),
        (0.50, "Weekend forecast error at 31 sites"),
    ]:
        fig.text(x, 0.975, label, fontsize=6.7, weight="bold", va="top")

    left = fig.add_axes([0.104, 0.245, 0.341, 0.619])
    x = np.arange(len(weekday))
    lower = left.fill_between(x, visits.q25, visits.q75, color=style.LIGHT_BLUE, alpha=0.48, lw=0)
    (line,) = left.plot(x, visits["median"], color=style.BLUE, lw=1.2, marker="o", ms=2.7)
    left.set(
        xlim=(-0.18, 6.18),
        ylim=(0, 162),
        xticks=x,
        xticklabels=weekday,
        yticks=[0, 50, 100, 150],
        ylabel="Visits (% of site median)",
    )
    left.grid(axis="y")
    left.legend(
        [line, lower],
        ["Median", "Middle 50%"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=2,
    )

    right = fig.add_axes([0.702, 0.245, 0.276, 0.619])
    y = np.arange(len(errors))
    right.barh(
        y, errors, color=[style.MID_GREY, style.BLUE, style.TEXT_TEAL, style.TEXT_TEAL], height=0.47
    )
    for row, error in enumerate(errors):
        right.text(error + 0.34, row, f"{error:.2f}", va="center", fontsize=6.5)
    right.set(
        xlim=(0, 16.8),
        ylim=(3.55, -0.55),
        yticks=y,
        yticklabels=[
            "Other trusts’ mean",
            "Past visits",
            "Past meter data",
            "Meter data and visits",
        ],
        xticks=[0, 5, 10, 15],
        xlabel="Mean absolute error\n(percentage points)",
    )
    right.tick_params(axis="y", length=0, pad=3)
    right.spines["left"].set_visible(False)
    right.spines["bottom"].set_bounds(0, 15)
    right.grid(axis="x")

    output = HERE / "figures" / "mobility.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(
        output,
        metadata={
            "Title": "Hospital visits and weekend electricity forecasts",
            "Subject": ATTRIBUTION,
            "CreationDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
