"""Figure 4f: the input sets of the 2024 visit study: change in site-scaled CRPS of the tree-based
model when each group of inputs is added, one and two days ahead.

2024 visit study: 31 sites in 15 trusts, 61 test dates in November and December 2024, the same
86,632 readings for every input set. Each estimate is LightGBM with the input minus LightGBM
without it:
- calendar: against the meter history;
- temperature forecast: against meter and calendar;
- site visits (counts of the last complete day and of the last same weekday, past days only),
  road traffic (median count of the same weekday 10 to 17 weeks before) and both: each against
  meter, calendar and temperature. A traffic value exists on 45% of the test site-days (16 of
  the 31 sites); elsewhere the input is missing and the model can only ignore it.
The calendar is the positive control: on this sample and with this test its gain is detected.

95% intervals: draws of 14-day date blocks; the two months hold only five blocks (913 of 999
draws usable), so the intervals are rough. All markers are open: the 2024 sample, as in panel a.
The data file also holds the 16 sites at which every input was present (38,506 readings).
"""

import _fig4 as F
import _paper as P
import pandas as pd

STEPS = {  # (input set, compared with) -> tick label; fixed order
    ("calendar", "load"): "calendar",
    ("weather", "calendar"): "temperature\nforecast",
    ("weather_visits", "weather"): "site\nvisits",
    ("weather_roads", "weather"): "road\ntraffic",
    ("weather_visits_roads", "weather"): "visits and\ntraffic",
}
AGAINST = {
    "load": "meter history",
    "calendar": "meter history and calendar",
    "weather": "meter history, calendar and temperature forecast",
}
SHIFT = {1: -0.13, 2: 0.13}
SAMPLES = {"all": "all 31 sites", "all_inputs_observed": "16 sites with every input"}


def main():
    tables = []
    for sample, name in SAMPLES.items():
        paired = F.ladder_changes(sample).set_index(["model", "reference", "lead"])
        for (model, reference), label in STEPS.items():
            for lead in F.LEAD_MARKERS:
                r = paired.loc[(model, reference, lead)]
                tables.append(
                    dict(
                        sample=name,
                        input_added=label.replace("\n", " "),
                        compared_with=AGAINST[reference],
                        lead_days=lead,
                        crps_change_points=r.change,
                        lo=r.lo,
                        hi=r.hi,
                        readings=int(r.readings),
                        sites=int(r.sites),
                        dates=int(r.dates),
                        date_blocks=int(r.blocks),
                        bootstrap_draws=int(r.bootstrap_draws),
                    )
                )
    data = pd.DataFrame(tables)
    shown = data[data["sample"] == SAMPLES["all"]]
    assert shown.readings.eq(86632).all() and shown.sites.eq(31).all()
    fig, ax = P.st.figure(P.st.SINGLE_COLUMN)
    P.st.reference_line(ax, 0)
    for lead, marker in F.LEAD_MARKERS.items():
        part = shown[shown.lead_days == lead]
        for x, r in enumerate(part.itertuples(index=False)):
            F.interval(
                ax, x + SHIFT[lead], r.crps_change_points, r.lo, r.hi, F.TREE, marker, filled=False
            )
        ax.plot([], [], label=F.LEAD_NAMES[lead], **F.marker_style(F.TREE, marker, filled=False))
    ax.set_xticks(range(len(STEPS)), list(STEPS.values()))
    ax.set(
        xlim=(-0.5, len(STEPS) - 0.5),
        ylim=(-1.0, 0.2),
        yticks=[-1, -0.8, -0.6, -0.4, -0.2, 0, 0.2],
        xlabel=f"Input added to {F.TREE_NAME}",
        ylabel=F.CRPS_CHANGE_TWO_LINES,
    )
    P.st.style_axis(ax, grid="y")
    ax.tick_params(axis="x", length=0)
    P.st.add_bottom_legend(ax, anchor_y=-0.3, bottom=0.34)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.985)
    F.full_width(fig)
    P.save(fig, "fig4f_visit_study_inputs", data=data.round(5))


if __name__ == "__main__":
    main()
