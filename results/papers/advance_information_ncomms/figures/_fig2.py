"""Shared definitions for Figure 2 and Table 1 (how predictable are sites from their meter history?).

Every score comes from the v2 scorer (``code/scripts/hospital_forecast_v2/score.py``, class
``Panel``), so that the figure and the table agree with ``scores/scores.csv`` to the last digit;
nothing is re-derived here. ``fig2_scores.py`` scores every forecast file that exists once and writes
the frozen tables of ``SCORES``; the panel scripts, ``table1.py`` and ``fig2_numbers.py`` read only
those tables (and, for the example fan of panel a, the forecast file itself).

Definitions (v2 protocol; methods section "Scores"):
- a case is one site, target day and lead; a forecast is issued at 16:30 local time on day d - h
  for the 48 half-hours of day d, at leads h of 1, 2, 7 and 14 days. Test cases: every eligible
  site-day from 1 June 2025 to 8 May 2026 (340 dates, 77 sites); scored half-hours: original
  readings only, clock-change days never scored;
- WIS: twice the mean pinball loss over the quantiles 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95;
  site-scaled WIS (%): a site's mean WIS over its scored half-hours divided by its fixed mean
  import over the training period (1 June 2023 to 30 March 2025; ``roster.scale_kwh``), x 100,
  averaged over sites with equal weight. CRPS (%) likewise, from all 13 quantile levels;
- 80% coverage: share of scored half-hours inside the 0.10 to 0.90 quantiles, pooled over
  half-hours (%); 80% width: mean 0.90 minus 0.10 quantile over scored half-hours, in kWh
  (pooled over half-hours, so large sites weigh more);
- paired differences (a - b) are equal-site means on identical half-hours; 95% intervals resample
  14-day calendar blocks of target days jointly over sites (3,999 draws, seed 413: the scorer's
  ``Panel.paired``). Sign: negative = a scores lower (better) than b.

Model names, roles, markers and order are fixed here once (``MODELS``), simple to complex; never
sort by score. No site code, trust, name or postcode leaves this module: sites carry the anonymous
index of ``P.v2_panel`` (1..77 in order of pre-test mean import).
"""

import importlib
import json
import sys
from pathlib import Path

import _paper as P
import pandas as pd
from _fig1 import pin_width  # noqa: F401  (re-exported for the panel scripts)

V2_CODE = P.ROOT / "code/scripts/hospital_forecast_v2"
FORECASTS = P.V2 / "forecasts"
SCORES = P.FIG / "fig2_scores"  # frozen score tables written by fig2_scores.py
TEST_DAYS = 340
LEADS = (1, 2, 7, 14)
CONTEXTS = (672, 8192, 32768)  # half-hours of history read by the pretrained models
REFERENCE = (
    "large_c32768_none"  # Chronos-3 Large, all history up to 32,768 half-hours, no covariates
)
SITE_RIVAL = "lgb_long"  # panel d: Chronos-3 Large minus this model, per site

# Roles (user's assignment for this figure): rules = simple baseline (grey), statistical models =
# classical (sky blue), LightGBM = specialist (bluish green), Chronos = foundation model (blue).
ROLE_COLORS = {
    "rule": P.st.ROLE_COLORS["simple_baseline"],
    "statistical": P.st.ROLE_COLORS["classical_model"],
    "trained": P.st.ROLE_COLORS["specialist_model"],
    "foundation": P.st.ROLE_COLORS["foundation_model"],
}
ROLE_TITLES = {  # row groups of Table 1
    "rule": "Reference rules",
    "statistical": "Statistical models",
    "trained": "Trained models",
    "foundation": "Pretrained models (no training on these data)",
}
OBSERVED_COLOR = P.st.ROLE_COLORS["reference"]

# forecast key -> (display name, role, marker, history in half-hours or None). Order: simple to
# complex, the order of every panel, legend and table row. Markers distinguish models of one role.
MODELS = {
    "last_reading": ("Last reading", "rule", "v", None),
    "climatology": ("Climatology", "rule", "D", None),
    "weekly_persistence": ("Weekly persistence", "rule", "o", None),
    "weekly_analogue": ("Weekly analogue", "rule", "s", None),
    "sarima": ("Seasonal ARIMA", "statistical", "o", None),
    "lear": ("LEAR", "statistical", "^", None),
    "kde": ("Kernel density, without holiday class", "statistical", "D", None),
    "kde_holiday": ("Kernel density, with holiday class", "statistical", "s", None),
    "lgb_meter": ("LightGBM, recent readings", "trained", "o", None),
    "lgb_calendar": ("LightGBM, calendar features", "trained", "^", None),
    "lgb_long": ("LightGBM, long-history features", "trained", "s", None),
    "lgb_long_refit": (
        "LightGBM, long-history features, refitted every 28 days",
        "trained",
        "D",
        None,
    ),
    "chronos2_c672_none": ("Chronos-2", "foundation", "^", 672),
    "chronos2_c8192_none": ("Chronos-2", "foundation", "^", 8192),
    "base_c32768_none": ("Chronos-3 Base", "foundation", "s", 32768),
    "large_c672_none": ("Chronos-3 Large", "foundation", "o", 672),
    "large_c8192_none": ("Chronos-3 Large", "foundation", "o", 8192),
    "large_c32768_none": ("Chronos-3 Large", "foundation", "o", 32768),
}
MODEL_ORDER = list(MODELS)

# Panel b: one line per rung of the ladder, one model per role: the weekly analogue (reference
# rule), kernel density with holiday class (statistical; the Arora-Taylor special-day model),
# LightGBM with long-history features (trained) and Chronos-3 Large (pretrained). All models are in
# Table 1; six full names do not fit three to a row under a 3.5 in panel. Panel e shows the same
# four, so it reuses the key of b. Panel c: the pretrained models at each history length, with two
# comparators drawn as points at the history their inputs span.
LADDER = ["weekly_analogue", "kde_holiday", "lgb_long", REFERENCE]
CONTEXT_LINES = {  # family -> keys in order of history
    "Chronos-3 Large": ["large_c672_none", "large_c8192_none", "large_c32768_none"],
    "Chronos-3 Base": ["base_c32768_none"],
    "Chronos-2": ["chronos2_c672_none", "chronos2_c8192_none"],
}
# History spanned by the inputs of the two comparators in panel c (half-hours): the weekly
# analogue averages the 8 latest same-weekday readings (8 weeks); the long-history LightGBM reads
# up to 52 weekly readings and the reading 364 days earlier (52 weeks; its holiday ratio can reach
# further back, and it was trained on the pooled training period).
COMPARATOR_HISTORY = {"weekly_analogue": 8 * 336, "lgb_long": 52 * 336}
RELIABILITY = LADDER
WIS_LABEL = "WIS (% of training-period mean import)"


def name(key: str, history: bool = False) -> str:
    """Display name of a forecast key; ``history`` adds the pretrained model's history length."""
    label, _, _, ctx = MODELS[key]
    return f"{label}, {P.history_name(ctx)}" if history and ctx else label


def role(key: str) -> str:
    return MODELS[key][1]


def color(key: str) -> str:
    return ROLE_COLORS[role(key)]


def marker(key: str) -> str:
    return MODELS[key][2]


PRODUCT_NAMES = ("LightGBM", "Chronos", "LEAR")  # keep their capitals in legends


def legend_label(key: str) -> str:
    """Legend entry: descriptive names in lower case (product names keep their capitals), the part
    after the first comma on a second line so that three entries fit across a panel. Pass
    ``lowercase=False`` to ``add_bottom_legend``: its rule would turn LightGBM into lightGBM."""
    label = name(key)
    if not label.startswith(PRODUCT_NAMES):
        label = label[:1].lower() + label[1:]
    return label.replace(", ", ",\n", 1)


def v2():
    """The v2 ``common`` and ``score`` modules, imported from their own folder (``_paper`` puts the
    archived benchmark folder, which holds a different ``score.py``, first on ``sys.path``)."""
    folder = str(V2_CODE)
    for mod in ("common", "score"):
        loaded = sys.modules.get(mod)
        if loaded is not None and Path(loaded.__file__).resolve().parent != V2_CODE:
            raise ImportError(f"another '{mod}' module is already imported: {loaded.__file__}")
    sys.path.insert(0, folder)
    try:
        common = importlib.import_module("common")
        score = importlib.import_module("score")
    finally:
        sys.path.remove(folder)
    for mod in (common, score):
        assert Path(mod.__file__).resolve().parent == V2_CODE, mod.__file__
    return common, score


def forecast_file(key: str, lead: int) -> Path:
    """Path of a forecast file (no folder is created; ``common.forecast_path`` would make one)."""
    return FORECASTS / f"d{lead:02d}" / f"{key}.npy"


def site_index() -> pd.DataFrame:
    """Roster column j -> anonymous site index, site group and use class (no site code)."""
    _, _, sites = P.v2_panel()
    return sites[["j", "site", "group", "use"]]


# ------------------------------------------------------------------------------------------- #
# Frozen score tables (written by fig2_scores.py)
# ------------------------------------------------------------------------------------------- #
def manifest() -> dict:
    return json.loads((SCORES / "manifest.json").read_text())


def check_fresh():
    """Warn when a forecast file is newer than the score tables or a new one has appeared."""
    m = manifest()
    stale = []
    for lead in LEADS:
        for key in MODEL_ORDER:
            path = forecast_file(key, lead)
            if not path.exists():
                continue
            seen = m["files"].get(f"d{lead:02d}/{key}")
            if seen is None or path.stat().st_mtime_ns != seen["mtime_ns"]:
                stale.append(f"d{lead:02d}/{key}")
    if stale:
        print("WARNING: score tables older than forecasts; rerun fig2_scores.py:", ", ".join(stale))
    return stale


def summary() -> pd.DataFrame:
    """One row per (lead, model) that exists: the scorer's summary (wis, crps, ae, bias, q90 in %
    of training-period mean import; cover80 in %; width80_kwh, wis_kwh in kWh; ...)."""
    return pd.read_csv(SCORES / "summary.csv")


def score_grid(metric: str = "wis") -> pd.DataFrame:
    """metric as a (model x lead) table in the fixed model order; NaN where no forecast exists."""
    s = summary().pivot(index="model", columns="lead", values=metric)
    return s.reindex(index=MODEL_ORDER, columns=list(LEADS))


def sites() -> pd.DataFrame:
    """Per (lead, model, site): site-scaled WIS (%), scored half-hours, anonymous site index."""
    return pd.read_csv(SCORES / "sites.csv")


def pairs() -> pd.DataFrame:
    """Paired differences a - b in site-scaled WIS (points) with the scorer's 95% interval."""
    return pd.read_csv(SCORES / "pairs.csv")


def site_pairs() -> pd.DataFrame:
    """Per site: Chronos-3 Large minus ``SITE_RIVAL`` (points) with a 95% per-site interval."""
    return pd.read_csv(SCORES / "site_pairs.csv")


def reliability() -> pd.DataFrame:
    """Lead 1: share of scored half-hours with outcome at or below each quantile level (%)."""
    return pd.read_csv(SCORES / "reliability.csv")


def model_legend(keys, line=True):
    """Handles and labels for ``keys`` in the fixed order (line with marker, or marker only)."""
    from matplotlib.lines import Line2D

    keys = [k for k in MODEL_ORDER if k in set(keys)]
    handles = [
        Line2D(
            [],
            [],
            color=color(k),
            ls="-" if line else "none",
            lw=P.st.LINEWIDTH["secondary"],
            marker=marker(k),
            ms=P.st.MARKER_SIZE,
            mec="white",
            mew=P.st.MARKER_EDGE,
        )
        for k in keys
    ]
    return handles, [legend_label(k) for k in keys]
