"""Names, colours and loaders shared by the panels of Figure 2 (the covariates).

Only what more than one panel needs, so that the panels agree:

- colours: how a source is known when a forecast is issued (panel a), the raw and the calibrated
  temperature ensemble (panels c to e), and an activity covariate against the meter (panels f, g).
  All are Okabe-Ito slots of the project style helper. No forecasting model appears in this figure,
  so the model role colours of ``_paper`` are not used here;
- the 2024 visit study: its 31 sites, their half-hourly import, the daily visit counts and the
  road counters. No site, trust, outline or counter identifier leaves these functions in a plotted
  value or a data file.

Time: meter stamps are wall-clock time (``P.wall_clock``); ERA5 and ECMWF stamps are true UTC.
"""

import json
import sys

import _paper as P
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.patches import Rectangle

_SCOPE = str(P.ROOT / "code/scripts/research_scope")
if _SCOPE not in sys.path:
    sys.path.insert(0, _SCOPE)

# How a source is known at the 16:30 issue (panel a); fixed order.
KNOWN_ORDER = [
    "known in advance",
    "forecast",
    "past values, to the issue time",
    "past values, published later",
]
KNOWN_COLORS = dict(
    zip(
        KNOWN_ORDER,
        [
            P.st.COLORS["bluish_green"],
            P.st.COLORS["orange"],
            P.st.COLORS["black"],
            P.st.COLORS["grey"],
        ],
        strict=True,
    )
)
# The temperature ensemble before and after calibration (panels c to e). The raw ensemble takes the
# colour of a forecast in panel a.
RAW_COLOR = P.st.COLORS["orange"]
CALIBRATED_COLOR = P.st.COLORS["blue"]
RAW_NAME = "raw ensemble"
CALIBRATED_NAME = "calibrated (EMOS and ECC)"
# An activity covariate (site visits, road traffic) against the meter (observed, black).
COVARIATE_COLOR = P.st.COLORS["reddish_purple"]

# Margins shared by the six small panels, so that their axes align in a row of the figure.
MARGINS = {"left": 0.17, "right": 0.975, "top": 0.975}
LEGEND = {"anchor_y": -0.2, "bottom": 0.32}

STUDY_2024 = P.STUDY_2024 / "mobility"
TEST_2024 = ("2024-11-01", "2024-12-31")
YEAR_2024 = ("2024-01-01", "2024-12-31")
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def finish(fig, ax, **legend):
    """Legend below the axes, the shared margins, and the export box pinned to the canvas.

    The export crops to the drawn artists; an invisible rectangle over the whole canvas makes every
    panel export at its specification size, so that panels in one row get the same scale and their
    axes align (recorded exception to the tight crop; nothing is drawn).
    """
    P.st.add_bottom_legend(ax, **{**LEGEND, **legend})
    fig.subplots_adjust(**MARGINS)
    pin_canvas(fig)


def pin_canvas(fig):
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, fill=False, linewidth=0))


def parquet_range(path, column):
    """First and last value of a column from the Parquet statistics (a file or a folder of files);
    no data page is read."""
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    low, high = [], []
    for file in files:
        meta = pq.ParquetFile(file).metadata
        k = meta.schema.names.index(column)
        for g in range(meta.num_row_groups):
            stats = meta.row_group(g).column(k).statistics
            low.append(stats.min)
            high.append(stats.max)
    return pd.Timestamp(min(low)), pd.Timestamp(max(high))


def ordinary_days(index):
    """Days that are neither English bank holidays nor in the Christmas and New Year break
    (24 December to 2 January)."""
    index = pd.DatetimeIndex(index)
    christmas = (index.month == 12) & (index.day >= 24)
    new_year = (index.month == 1) & (index.day <= 2)
    return ~index.isin(P.bank_holidays()) & ~christmas & ~new_year


def sites_2024():
    """Site codes of the 2024 visit study (31 sites in 15 trusts); for joins only."""
    roster = pd.read_csv(STUDY_2024 / "roster.csv")
    assert len(roster) == 31 and roster.organisation_name.nunique() == 15
    return list(roster.site)


def import_2024():
    """Half-hourly import (kWh) of the 31 sites, wall-clock index, NaN without an original reading."""
    from design import load

    _, _, arrays = load("mobility")
    sites = sites_2024()
    assert arrays["y"].shape[1] == len(sites)
    return pd.DataFrame(arrays["y"], index=P.wall_clock(arrays["utc"]), columns=sites)


def visit_counts():
    """Daily visits to the outline of each of the 31 sites, 1 January to 31 December 2024, and the
    numbers of outlines in the provider's file and of sites linked one to one."""
    from updated_mobility import source

    counts, _, _, matched = source()
    sites = sites_2024()
    assert pd.Index(sites).isin(matched.index).all()
    visits = counts[matched.reindex(sites).to_numpy()].set_axis(sites, axis=1)
    return visits, {"outlines": counts.shape[1], "sites_linked": len(matched)}


def road_counters():
    """The National Highways counter linked to each site of the 2024 study and its daily counts.

    Returns (link, flows): ``link`` has one row for each linked site (distance_km, counter), and
    ``flows`` maps the counter to its daily table (``vehicles``: total of a day reported with 100%
    quality; ``historical_vehicles``: median of the same weekday 9 to 16 weeks before that day).
    Reads the cached responses only: a missing cache file raises, nothing is requested.
    """
    import traffic_webtris as tw

    def cached_only(endpoint, cache_name, params=None):
        path = tw.CACHE / cache_name
        if not path.exists():
            raise FileNotFoundError(f"no cached road count file {cache_name}")
        return json.loads(path.read_bytes())

    tw.fetch = cached_only
    assert tw.MAX_KM == 5
    link = (
        pd.read_parquet(tw.JOIN, columns=["site_code", "detector_id", "distance_km"])
        .dropna()
        .drop_duplicates()
    )
    all_sites = link.site_code.nunique()
    link = link.loc[link.site_code.isin(sites_2024())].reset_index(drop=True)
    assert link.site_code.is_unique and link.detector_id.is_unique
    flows = {d: tw.public_daily(str(d)).set_index("day") for d in link.detector_id}
    link["complete_2024"] = [
        int(flows[d].loc[YEAR_2024[0] : YEAR_2024[1], "vehicles"].notna().sum())
        for d in link.detector_id
    ]
    link.attrs["sites_with_counter_all_cohorts"] = all_sites
    link.attrs["window"] = (tw.START, tw.END)
    return link, flows


def weekday_profile(daily):
    """Each site's mean by day of the week on ordinary days, in % of the mean of its seven
    weekday means (rows Mon..Sun, columns sites)."""
    daily = daily.loc[ordinary_days(daily.index)]
    by_day = daily.groupby(daily.index.dayofweek).mean()
    return 100 * by_day / by_day.mean()


def complete_daily_mean(y, minimum=44):
    """Mean import of each wall-clock day with at least ``minimum`` of its 48 half-hours read."""
    day = y.index.normalize()
    count = y.notna().groupby(day).sum()
    return y.groupby(day).mean().where(count >= minimum)


def quartiles(table):
    """Median and quartiles over the columns of a table (one row for each index value)."""
    return pd.DataFrame(
        {
            "median": table.median(axis=1),
            "q25": table.quantile(0.25, axis=1),
            "q75": table.quantile(0.75, axis=1),
            "sites": table.notna().sum(axis=1),
        }
    )


def ecc_spread_factor(members=51):
    """Standard deviation of the ECC-Q members of a unit normal: the calibrated member at rank r
    is the quantile at level r / (members + 1)."""
    from scipy.special import ndtri

    return float(np.std(ndtri(np.arange(1, members + 1) / (members + 1)), ddof=1))
