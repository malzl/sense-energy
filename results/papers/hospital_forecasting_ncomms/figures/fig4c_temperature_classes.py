"""Figure 4c: gain of the tree-based model from the temperature forecast, by temperature class.

Main test, one and two days ahead: LightGBM with the issued ECMWF control forecast of temperature
and its heating and cooling values minus LightGBM with meter and calendar, on the readings of each
class.
Classes of a site-day, from the forecast itself (known at issue): the forecast daily mean of the
target day against the mean of the same-lead forecasts of the seven days before (colder by 3 C or
more, within 3 C, warmer by 3 C or more), and the level of the forecast daily mean (5 C or less,
5 to 18 C, 18 C or more). A site-day is in one class of each family.

95% intervals: 3,999 draws of the 25 14-day date blocks of the test, sites with equal weight; a
site without readings of the class in a draw drops out of that draw. The four outer classes hold
13 to 19 test dates each. No correction for the 12 comparisons. Below zero the input helped.
"""

import _fig4 as F
import _paper as P
import numpy as np
import pandas as pd

CLASSES = {  # name in the result file -> tick label; fixed order, cold to warm in each family
    "Colder by 3 C or more": "colder by 3 °C or more",
    "Within 3 C": "within 3 °C",
    "Warmer by 3 C or more": "warmer by 3 °C or more",
    "Daily mean 5 C or less": "5 °C or less",
    "Daily mean 5 to 18 C": "5 to 18 °C",
    "Daily mean 18 C or more": "18 °C or more",
}
FAMILY = {
    **dict.fromkeys(list(CLASSES)[:3], "change against the seven days before"),
    **dict.fromkeys(list(CLASSES)[3:], "forecast daily mean"),
}
SHIFT = {1: -0.17, 2: 0.17}


def main():
    days = pd.read_csv(F.WEATHER_DAYS).set_index(["lead", "group"])
    assert days.blocks.eq(25).all() and days.draws.eq(3999).all()
    # A wider gap separates the two families of classes.
    position = np.arange(len(CLASSES)) + np.repeat([0.0, 0.6], 3)
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0, axis="x")
    for lead, marker in F.LEAD_MARKERS.items():
        for y, name in zip(position, CLASSES, strict=True):
            r = days.loc[(lead, name)]
            F.interval(
                ax,
                y + SHIFT[lead],
                r.change_pp,
                r.change_lo,
                r.change_hi,
                F.TREE,
                marker,
                horizontal=True,
            )
        ax.plot([], [], label=F.LEAD_NAMES[lead], **F.marker_style(F.TREE, marker))
    ax.set_yticks(position, CLASSES.values())
    ax.set_ylim(position[-1] + 0.6, -0.6)
    ax.set(xlim=(-1.1, 0.25), xticks=[-1, -0.75, -0.5, -0.25, 0, 0.25])
    # The label is longer than the axis: it ends with the axis, so that it stays inside the panel.
    ax.set_xlabel(F.CRPS_CHANGE, loc="right")
    ax.set_xticklabels(["−1", "−0.75", "−0.5", "−0.25", "0", "0.25"])
    P.st.style_axis(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    P.st.add_bottom_legend(ax, anchor_y=-0.2, bottom=0.27)
    fig.subplots_adjust(left=0.36, right=0.955, top=0.985)
    F.full_width(fig)
    data = days.loc[[(lead, name) for lead in F.LEAD_MARKERS for name in CLASSES]].reset_index()
    data.insert(1, "family", data.group.map(FAMILY))
    data["group"] = data.group.map(CLASSES).str.replace("°C", "C")
    keep = [
        "lead",
        "family",
        "group",
        "change_pp",
        "change_lo",
        "change_hi",
        "readings",
        "share_readings_pct",
        "site_days",
        "dates",
        "sites",
        "calendar_ncrps",
        "weather_ncrps",
        "contribution_pp",
        "share_of_total_pct",
        "total_change_pp",
        "total_lo",
        "total_hi",
        "blocks",
        "draws",
    ]
    data = data[keep].rename(
        columns={
            "lead": "lead_days",
            "group": "class",
            "change_pp": "crps_change_points",
            "change_lo": "lo",
            "change_hi": "hi",
            "calendar_ncrps": "crps_without_temperature_pct",
            "weather_ncrps": "crps_with_temperature_pct",
            "contribution_pp": "part_of_all_days_change_points",
            "share_of_total_pct": "share_of_all_days_change_pct",
            "total_change_pp": "all_days_change_points",
            "total_lo": "all_days_lo",
            "total_hi": "all_days_hi",
        }
    )
    P.save(fig, "fig4c_temperature_classes", data=data.round(5))


if __name__ == "__main__":
    main()
