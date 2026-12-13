"""Shared settings for the figure panels of the Nature Communications draft (2026-12-11).

Every panel is ONE plot in its own script (``figN<letter>_<name>.py``), drawn with the project style
helper (``sense_energy.visualization.style``, the binding figure specification) at one of its
sizes, and exported with :func:`save` as ``<name>.pdf`` (vector), ``<name>.png`` and
``<name>_data.csv``. Panels are assembled in LaTeX (``panels.tex``); panel letters, titles and
captions live in LaTeX, never in the artwork.

Conventions fixed here so that all figures agree:
- model names, order, role colours and markers (``MODELS``);
- leads (``LEADS``), site-use classes and colours (``USE_ORDER``, ``USE_COLORS``), day kinds;
- the 77-site forecasting panel (``panel()``, ``site_table()``); no site, trust or postcode is
  ever printed in a figure or a data file (use the anonymous index of ``site_table()``);
- meter stamps are local wall-clock time stored with a UTC label: read them with ``wall_clock``
  and never convert them to Europe/London (true-UTC sources such as ERA5 are converted to local
  time before a join).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parent
PAPER = FIG.parent
ROOT = PAPER.parents[2]
for _p in ("code/src", "code/scripts/hospital_forecast"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

from sense_energy.visualization import style as st  # noqa: E402

st.configure_matplotlib()

STUDY = ROOT / "results/experiments/hospital_forecast/main"
STUDY_2024 = (
    ROOT / "results/experiments/hospital_forecast"
)  # the 2024 visit study lives beside main
DRIVERS = ROOT / "results/experiments/drivers"
WEATHER_CAL = ROOT / "results/experiments/weather_calibration"
DECK = ROOT / "results/briefings/hospital_forecasting_deck"
INTERIM = ROOT / "code/data/interim"
SCORES = STUDY / "classic_benchmark/proper_scores"

LEADS = [1, 2, 3, 7, 14]
TRAIN = ("2023-06-01", "2025-03-30")
VALIDATION = ("2025-04-01", "2025-05-30")
TEST = ("2025-06-01", "2026-05-08")

# Roles: simple rule, trained on our sites, pretrained foundation model (zero-shot).
ROLE_COLORS = {
    "rule": st.ROLE_COLORS["simple_baseline"],
    "trained": st.ROLE_COLORS["classical_model"],
    "foundation": st.ROLE_COLORS["foundation_model"],
    "observed": st.ROLE_COLORS["reference"],
}
ROLE_NAMES = {"rule": "simple rule", "trained": "trained model", "foundation": "foundation model"}
# key in the scorecard -> (display name, role, marker). The order is the paper's order, simple to
# complex; never sort by performance.
MODELS = {
    "last_reading": ("Last reading", "rule", "o"),
    "climatology": ("Site climatology", "rule", "o"),
    "weekly_persistence": ("Weekly persistence", "rule", "o"),
    "seasonal_ema": ("Seasonal average", "rule", "o"),
    "seasonal_sarima": ("Seasonal ARIMA", "rule", "o"),
    "lear": ("LEAR", "trained", "s"),
    "lgb_q_load": ("LightGBM, meter", "trained", "s"),
    "lgb_q_calendar": ("LightGBM, meter and calendar", "trained", "s"),
    "chronos2_c8192": ("Chronos-2", "foundation", "v"),
    "t0gamma_all_history": ("T0-gamma", "foundation", "^"),
    "timestral_c32768": ("Timestral", "foundation", "D"),
    "chronos3_c32768": ("Chronos-3 Base", "foundation", "P"),
    "large_c32768": ("Chronos-3 Large", "foundation", "o"),
}
MODEL_ORDER = list(MODELS)

USE_ORDER = [
    "acute inpatient",
    "community inpatient",
    "mental health",
    "non-inpatient",
    "other or unknown",
]
USE_COLORS = dict(
    zip(
        USE_ORDER,
        [
            st.COLORS["vermillion"],
            st.COLORS["orange"],
            st.COLORS["reddish_purple"],
            st.COLORS["bluish_green"],
            st.COLORS["light_grey"],
        ],
        strict=True,
    )
)
# On-site combined heat and power: colours not used for site use or for model roles.
CHP_COLORS = {False: st.COLORS["black"], True: st.COLORS["vermillion"]}
DAY_KINDS = ["weekday", "Saturday", "Sunday", "bank holiday"]
DAY_COLORS = dict(
    zip(
        DAY_KINDS,
        [st.COLORS["black"], st.COLORS["grey"], st.COLORS["sky_blue"], st.COLORS["vermillion"]],
        strict=True,
    )
)


def save(fig, name, data=None, png_dpi=600):
    """Write figures/<name>.pdf, .png and the plotted data; closes the figure."""
    return st.save_figure(fig, FIG / name, png_dpi=png_dpi, data=data)


def wall_clock(stamps) -> pd.DatetimeIndex:
    """Meter stamps as naive local wall-clock time (the stored UTC label is dropped, not converted)."""
    index = pd.DatetimeIndex(pd.to_datetime(stamps))
    return index.tz_localize(None) if index.tz is not None else index


def panel():
    """The 77-site forecasting panel: (y, sites). ``y`` is half-hourly import in kWh, indexed by
    local wall-clock time, one column for each site code, NaN where no original reading exists."""
    from design import load

    _, keys, arrays = load("main")
    order = keys.drop_duplicates("j").set_index("j").site.sort_index()
    y = pd.DataFrame(arrays["y"], index=wall_clock(arrays["utc"]), columns=order.to_numpy())
    sites = site_table().set_index("site_code").loc[y.columns]
    return y, sites.rename_axis("site_code").reset_index()


def site_table() -> pd.DataFrame:
    """The 77 sites of the forecasting panel with site use, plant and an anonymous index.

    Columns kept: site_code and trust (for joins and bootstraps only, never for output), site
    (anonymous index 1..77 in order of mean_kw), use, chp (bool), heat_pump (True, False or NA where
    no estates return exists), mean_kw, latitude and longitude (round to 10 km before plotting),
    region. ``mean_kw`` comes from the site-factor study (whole record), not the training mean, and
    holds the one site whose meter is counted twice at double its level; use it to order sites
    only. For levels in kW use the training mean (see ``_fig1.site_mean_kw``).
    """
    sites = pd.read_csv(STUDY / "site_factors/sites.csv")
    sites = sites[sites.main].copy()
    sites["use"] = sites["use"].fillna("other or unknown")
    sites["chp"] = sites.chp.eq("on-site generation")
    # True, False, or missing (NA) where the site has no estates return (15 of the 77 sites).
    sites["heat_pump"] = sites.heat_pumps_any.map(
        lambda v: pd.NA if pd.isna(v) else str(v).startswith("heat pump")
    )
    sites = sites.sort_values("mean_kw").reset_index(drop=True)
    sites["site"] = np.arange(1, len(sites) + 1)
    keep = [
        "site_code",
        "trust",
        "site",
        "use",
        "chp",
        "heat_pump",
        "mean_kw",
        "latitude",
        "longitude",
        "region",
    ]
    return sites[keep]


def scores() -> pd.DataFrame:
    """The scorecard of the benchmark: one row for each model and lead (site_ncrps, site_nmae,
    coverage80, crps_kwh, mae_kwh, brier, ...). 239,703 readings, 77 sites, 69 dates."""
    return pd.read_csv(SCORES / "scores.csv")


def bank_holidays() -> pd.DatetimeIndex:
    from sense_energy.experiments.features import _holiday_set

    return pd.DatetimeIndex(pd.to_datetime(sorted(_holiday_set(range(2022, 2028)))))
