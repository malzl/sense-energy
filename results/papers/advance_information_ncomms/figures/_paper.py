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

Data of this draft (advance-information paper, v2): every figure reads ONLY the rebuilt v2 panel
(``V2``, ``v2_panel()``, ``v2_ledger()``), with its splits (``SPLITS``), the pre-test years
(``PRETEST``), compact site-use classes (``USE_CLASS_ORDER``) and the inpatient / non-inpatient groups
(``GROUP_ORDER``, ``GROUP_COLORS``). ``v2_panel()`` returns an anonymous site index only. The
archived-study loaders (``panel()``, ``site_table()``, ``scores()``) are kept for reference.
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

# The rebuilt (v2) forecasting panel (2026-12-13: wall-clock days, the duplicated meter dropped,
# pre-test screens). Figures of this draft read ONLY v2 data (see ``v2_panel`` below); the
# archived-study paths that follow are kept for reference and must not feed a new figure.
V2 = ROOT / "results/experiments/hospital_forecast_v2"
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


# --------------------------------------------------------------------------------------------- #
# The v2 panel (results/experiments/hospital_forecast_v2): the only data of this draft's figures.
# --------------------------------------------------------------------------------------------- #
SLOTS = 48  # half-hours of a local day; slot k starts at k x 30 min after local midnight
RECORD = ("2022-12-07", "2026-05-08")  # first and last local date of the panel
PRETEST = ("2023-06-01", "2025-05-31")  # the two years before the test period (descriptive stats)
VISIT_2024 = ("2024-04-01", "2024-12-31")  # window of the 2024 visit study (31 of the sites)
SPLITS = {"training": TRAIN, "validation": VALIDATION, "test": TEST}
SPLIT_COLORS = {
    "training": st.COLORS["grey"],
    "validation": st.COLORS["light_grey"],
    "test": st.COLORS["black"],
}
VISIT_COLOR = st.COLORS["blue"]

# Compact site-use classes of the v2 roster (from the register's site-use type and the roster's
# inpatient and acute flags); fixed order, top to bottom or left to right.
USE_CLASS_ORDER = [
    "acute",
    "community inpatient",
    "mental health",
    "other inpatient",
    "non-inpatient",
]
_INPATIENT_CLASS = {
    "Community hospital (with inpatient beds)": "community inpatient",
    "Mental Health (including Specialist services)": "mental health",
    "Mental Health and Learning Disabilities": "mental health",
    "Other inpatient": "other inpatient",
    "Mixed service hospital": "other inpatient",
}
# Two site groups used across the figures: sites with inpatient beds and all other sites (the
# split that separates the weekend reduction; acute against other sites does not, see Figure 1).
GROUP_ORDER = ["inpatient", "non-inpatient"]
GROUP_COLORS = {"inpatient": st.COLORS["vermillion"], "non-inpatient": st.COLORS["black"]}


def v2_ledger() -> dict:
    """Counts written by the v2 panel build (sites, meters, screens, cases)."""
    import json

    return json.loads((V2 / "ledger.json").read_text())


def v2_panel():
    """The v2 forecasting panel as ``(kwh, days, sites)``.

    ``kwh``: array (local date, slot, site) of original grid import in kWh per half-hour
    (float64), NaN where the slot holds no original reading (a reading at every member meter
    that is not missing, estimated, interpolated, zero or screened out). Slot 0..47 is the local
    wall-clock half-hour: the stored stamp is the Europe/London wall clock and nothing is
    converted. Site axis = roster column ``j``.

    ``days``: one row per local date: date, weekday (0 = Monday), holiday (bank holiday on a
    weekday), clock_change, kind (one of ``DAY_KINDS``), split (training, validation, test or
    None) and pretest (inside ``PRETEST``).

    ``sites``: one row per roster column, in panel order: j, site (anonymous index 1..77 in
    order of pre-test mean import, 1 = smallest), use (``USE_CLASS_ORDER``), group
    (``GROUP_ORDER``), acute, inpatient, chp (on-site combined heat and power), meters and
    mean_kw (mean import over ``PRETEST`` in kW, i.e. 2 x kWh per half-hour). No site code,
    name, trust, region or postcode leaves this function.
    """
    with np.load(V2 / "panel.npz") as f:
        y, slot = f["y"], f["slot"]
        day, weekday, holiday, clock = f["day"], f["weekday"], f["holiday"], f["clock_change"]
    n_days = len(slot) // SLOTS
    assert (slot == np.tile(np.arange(SLOTS), n_days)).all()
    kwh = y.astype("float64").reshape(n_days, SLOTS, y.shape[1])

    days = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(pd.to_datetime(day[::SLOTS])),
            "weekday": weekday[::SLOTS].astype(int),
            "holiday": holiday[::SLOTS] > 0,
            "clock_change": clock[::SLOTS],
        }
    )
    assert (days.date.dt.dayofweek == days.weekday).all()
    assert (days.date.iloc[0], days.date.iloc[-1]) == tuple(pd.Timestamp(d) for d in RECORD)
    days["kind"] = np.select(
        [days.holiday, days.weekday.eq(5), days.weekday.eq(6)],
        ["bank holiday", "Saturday", "Sunday"],
        "weekday",
    )
    days["split"] = None
    for name, (lo, hi) in SPLITS.items():
        days.loc[days.date.between(lo, hi), "split"] = name
    days["pretest"] = days.date.between(*PRETEST)

    roster = pd.read_csv(V2 / "roster.csv")
    assert (roster.j.to_numpy() == np.arange(kwh.shape[2])).all()
    sites = roster[["j", "acute", "inpatient", "chp", "meters"]].copy()
    sites["use"] = np.where(
        roster.acute,
        "acute",
        np.where(roster.inpatient, roster.site_use_type.map(_INPATIENT_CLASS), "non-inpatient"),
    )
    assert sites.use.isin(USE_CLASS_ORDER).all()
    sites["group"] = np.where(sites.inpatient, "inpatient", "non-inpatient")
    sites["mean_kw"] = 2.0 * np.nanmean(kwh[days.pretest.to_numpy()], axis=(0, 1))
    sites["site"] = sites.mean_kw.rank(method="first").astype(int)
    keep = ["j", "site", "use", "group", "acute", "inpatient", "chp", "meters", "mean_kw"]
    return kwh, days, sites[keep]


# --------------------------------------------------------------------------------------------- #
# Advance-information tests of the v2 protocol (H1-H4; code/scripts/hospital_forecast_v2/advance.py)
# --------------------------------------------------------------------------------------------- #
ADVANCE = V2 / "advance"  # holiday_dates, contrasts, labelled_dose, modifier_*, summary.json
# Model families of the v2 forecast keys ("<family>_c<history>_<calendar>"), full names only.
V2_MODEL_NAMES = {"large": "Chronos-3 Large", "base": "Chronos-3 Base", "chronos2": "Chronos-2"}
# Calendar input of an arm: none (meter history only), flag (bank-holiday indicator as a past and
# future input) and flag14 (the indicator kept only for holidays inside the last 672 half-hours).
CALENDAR_NAMES = {
    "none": "history only",
    "flag": "with holiday calendar",
    "flag14": "with holiday calendar, older labels removed",
}
ARM_A, ARM_B = "large_c32768_none", "large_c32768_flag"  # the two arms of the primary test
ARM_COLORS = {"none": st.COLORS["grey"], "flag": st.ROLE_COLORS["foundation_model"]}
# Holiday dates: confirmatory (22 weekday bank holidays, Jan 2023 to May 2025, never used in an
# earlier comparison) and development (the 7 test-year holidays). Filled markers = confirmatory,
# open markers = test year, in every panel of the advance-information figures.
ADVANCE_SPLIT_NAMES = {
    "confirm": "confirmatory, 2023 to May 2025",
    "dev": "test year (development)",
}
# Earlier weekday bank holidays wholly inside the model's history window at the issue.
VIEW_NAMES = {"0": "no earlier holiday in view", ">=1": "at least one in view"}
VIEW_COLORS = {"0": st.COLORS["orange"], ">=1": st.COLORS["black"]}


def history_name(half_hours: int) -> str:
    """'672 half-hours' style history length (thousands separated)."""
    return f"{half_hours:,} half-hours"


def arm_name(key: str, model: bool = True, history: bool = True, calendar: bool = True) -> str:
    """Display name of a v2 forecast key such as ``large_c32768_flag``: 'Chronos-3 Large,
    32,768 half-hours, with holiday calendar'. Parts can be left out; never show the key."""
    family, ctx, cal = key.split("_")
    parts = []
    if model:
        parts.append(V2_MODEL_NAMES[family])
    if history:
        parts.append(history_name(int(ctx.lstrip("c"))))
    if calendar:
        parts.append(CALENDAR_NAMES[cal])
    return ", ".join(parts)
