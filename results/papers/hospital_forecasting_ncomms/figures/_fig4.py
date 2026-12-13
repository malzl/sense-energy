"""Names, markers and loaders shared by the panels of Figure 4 (the value of covariates).

Only what more than one panel needs, so that the panels agree.

Encodings of the figure
- colour: the role of the model that receives the input (``_paper``): the tree-based model
  (LightGBM) in the trained-model colour, the foundation models in theirs, observed demand black;
- marker fill: the sample. Filled: the main test (77 sites, 69 dates, June 2025 to May 2026).
  Open: the 2024 visit study (31 sites, 61 dates, November and December 2024);
- marker shape inside a panel: the model (panels a, d), the input (panel b) or the lead (panels c
  and f; a square for one day ahead as LightGBM in panel a, a triangle for two days).

Sign: every change is the forecast with the input minus the forecast without it, in site-scaled
CRPS (each site's CRPS over its import on the scored readings, mean over sites, percentage
points). Below zero the input helped.
"""

import _paper as P
import pandas as pd
from matplotlib.lines import Line2D

HORIZONS = P.STUDY / "horizons"
VISIT_STUDY = P.STUDY_2024 / "mobility"
LADDER = VISIT_STUDY / "input_ladder"
WEATHER_DAYS = P.WEATHER_CAL / "weather_days.csv"

TREE = P.ROLE_COLORS["trained"]
FOUNDATION = P.ROLE_COLORS["foundation"]
OBSERVED = P.ROLE_COLORS["observed"]
TREE_NAME = "LightGBM"
TREE_MARKER = P.MODELS["lgb_q_calendar"][2]
CHRONOS2 = P.MODELS["chronos2_c8192"]
LARGE = P.MODELS["large_c32768"]
TEMPERATURE_MARKER = "D"  # the tree-based model with the temperature forecast (panels b and d)
LEAD_MARKERS = {1: TREE_MARKER, 2: "^"}
LEAD_NAMES = {1: "one day ahead", 2: "two days ahead"}
CRPS_CHANGE = "Change in site-scaled CRPS (percentage points)"
CRPS_CHANGE_TWO_LINES = "Change in site-scaled CRPS\n(percentage points)"

MAIN_TEST = "main test, June 2025 to May 2026"
VISIT_TEST = "2024 visit study, November and December 2024"


def marker_style(color, marker, filled=True):
    """Keyword arguments of one estimate: marker of the specification, filled or open."""
    return dict(
        marker=marker,
        color=color,
        markerfacecolor=color if filled else "white",
        markeredgecolor=color,
        markersize=P.st.MARKER_SIZE + (0 if filled else 0.5),
        markeredgewidth=P.st.MARKER_EDGE if filled else 1.0,
        linestyle="none",
    )


def full_width(fig):
    """Keep the nominal width of the panel in the exported files.

    The export crops each panel to its ink. Panels of one row would then get different widths and,
    scaled to the same column in LaTeX, different font sizes. A line without ink across the whole
    figure fixes the width (the height stays cropped). Call it last, before the export.
    """
    fig.add_artist(Line2D([0, 1], [0.5, 0.5], transform=fig.transFigure, linestyle="none"))


def interval(ax, position, value, lo, hi, color, marker, filled=True, horizontal=False):
    """One estimate with its 95% interval (a line without caps) at a position on the other axis."""
    line = dict(color=color, linewidth=P.st.LINEWIDTH["secondary"], solid_capstyle="butt", zorder=2)
    if horizontal:
        ax.plot([lo, hi], [position, position], **line)
        ax.plot([value], [position], zorder=3, **marker_style(color, marker, filled))
    else:
        ax.plot([position, position], [lo, hi], **line)
        ax.plot([position], [value], zorder=3, **marker_style(color, marker, filled))


def tree_changes():
    """Paired changes of the tree-based model on the main test, by input and lead.

    Calendar: meter and calendar minus meter only (five leads). Temperature: with the heating and
    cooling values of the issued control forecast minus meter and calendar (one and two days, the
    leads with a forecast for every reading). 239,703 readings, 77 sites, 69 dates; 95% intervals
    from 999 draws of 14-day date blocks.
    """
    paired = pd.read_csv(HORIZONS / "site_paired.csv")
    paired = paired[(paired.metric == "site_ncrps") & (paired.lead == paired.reference_lead)]
    scores = pd.read_csv(HORIZONS / "site_scores.csv")
    scores = scores[scores.group == "scheduled"].set_index(["lead", "model"])
    parts = []
    for name, model, reference in (
        ("calendar", "lgb_q_calendar", "lgb_q_load"),
        ("temperature forecast", "lgb_q_weather", "lgb_q_calendar"),
    ):
        rows = paired[(paired.model == model) & (paired.reference_model == reference)]
        support = scores.loc[[(lead, model) for lead in rows.lead], ["rows", "sites", "dates"]]
        assert support.rows.eq(239703).all() and support.sites.eq(77).all()
        parts.append(
            pd.DataFrame(
                dict(
                    input=name,
                    lead=rows.lead.to_numpy(),
                    change=rows.change_pp.to_numpy(),
                    lo=rows.lo.to_numpy(),
                    hi=rows.hi.to_numpy(),
                    readings=support.rows.to_numpy(),
                    sites=support.sites.to_numpy(),
                    dates=rows.dates.to_numpy(),
                    blocks=rows.blocks.to_numpy(),
                    draws=rows.bootstrap_draws.to_numpy(),
                )
            )
        )
    return pd.concat(parts, ignore_index=True)


def ladder_changes(sample="all"):
    """Paired changes between the input sets of the 2024 visit study, one and two days ahead.

    ``sample``: "all" (86,632 readings at 31 sites, 61 dates) or "all_inputs_observed" (38,506
    readings at the 16 sites with every input). 95% intervals from draws of 14-day date blocks;
    the two months hold only five blocks, and draws that leave a site without readings are dropped.
    """
    paired = pd.read_csv(LADDER / "paired.csv")
    paired = paired[(paired["sample"] == sample) & (paired.metric == "site_ncrps")]
    scores = pd.read_csv(LADDER / "scores.csv")
    scores = scores[scores["sample"] == sample].set_index(["lead", "model"])
    support = scores.loc[
        list(zip(paired.lead, paired.model, strict=True)), ["rows", "sites"]
    ].to_numpy()
    return paired.assign(readings=support[:, 0], sites=support[:, 1]).reset_index(drop=True)
