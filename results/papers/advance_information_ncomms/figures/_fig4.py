"""Shared loaders for Figure 4 (does advance information travel to other trusts, and does better
forecasting change a simple operational decision?), from frozen result files only. No forecast is
made or scored here; panel a refits the two-parameter line of ``advance.py`` (H4) once per left-out
trust, exactly as that script does, so that each held-out trust can be shown.

Panels and sources (``P.V2`` = results/experiments/hospital_forecast_v2):
- a: leave-one-trust-out working-week modifier, ``advance/modifier_cases.csv`` (one row per
  weekday-bank-holiday case: gain = A - B, pre-issue contrast) and ``roster.csv`` (j -> trust,
  used for grouping only; written by ``code/scripts/hospital_forecast_v2/advance.py``);
- b: visit counts at trusts excluded from fitting, ``visits/by_trust.csv`` (written by
  ``code/scripts/hospital_forecast_v2/visits_by_trust.py``, which reruns the audit's
  ``visit_transfer.py``), with the audit's aggregates (``AUDIT/visit_transfer.csv``) and
  date-block intervals (``AUDIT/visit_uncertainty.csv``);
- c, d: next-day review warning, ``warning/curves.csv`` and ``warning/summary.json`` (written by
  ``code/scripts/hospital_forecast_v2/warning.py``; read its docstring).

Definitions:
- a: a case is one site and weekday bank holiday at a one-day lead (issue 16:30 the day before);
  Chronos-3 Large with all available history up to 32,768 half-hours, arm A meter history only,
  arm B with the bank-holiday indicator as a past and future input. change = B - A in site-scaled
  WIS (points; the source column gain is A - B). contrast = 1 - weekend / weekday mean import
  over 08:00 to 18:00 in the 12 weeks before the issue, bank holidays excluded. For each of the
  18 trusts in turn, the line gain = b0 + b1 x contrast is fitted by least squares to the cases
  of the other 17 trusts and predicts the held-out trust's cases; the constant comparator is the
  mean gain of the other 17 trusts. Mean squared error over the held-out trust's cases, averaged
  over trusts with equal weight (advance.py: 118.8 against 152.7, 15 of 18 trusts better);
- b: recipient trusts of the 2024 visit cohort (31 sites, 15 trusts; test 1 November to
  31 December 2024, one-day lead, issue 16:30): a pooled LightGBM quantile model is fitted on the
  other 14 trusts and scored on the held-out trust. WIS in % of the site's mean import over the
  cohort's training months (1 April to 29 September 2024); a trust's value is the mean over its
  sites (each site's mean over its scored half-hours first). change = arm minus baseline
  (meter, calendar and issued temperature); positive = the visit inputs make the forecast worse;
- c, d: event = a site's largest half-hour import on the target day exceeds the 90th percentile
  of its daily maxima over complete training days; test year, one-day lead, target days with all
  48 half-hours original; a warning is issued when the forecast probability of the event reaches
  a threshold. Matched warning rate = the event rate (one warning per expected event).

Privacy: trusts carry an anonymous index only, separate in panels a (1..18, in order of the
trust's mean pre-issue contrast) and b (1..15, in order of the trust's baseline WIS); the two
indices do not refer to the same trusts. No trust, site name, site code or postcode leaves this
module.
"""

import json

import _paper as P
import numpy as np
import pandas as pd
from _fig1 import pin_width  # noqa: F401  (re-exported for the panel scripts)
from _fig2 import MODELS as FIG2_MODELS
from _fig2 import ROLE_COLORS

AUDIT = P.ROOT / "results/papers/hospital_forecasting_audit"
WARNING = P.V2 / "warning"
VISITS = P.V2 / "visits"
SEED = 413
DRAWS = 3999

# ------------------------------------------------------------------------------------------- #
# Panel a: leave-one-trust-out working-week modifier (advance.py H4)
# ------------------------------------------------------------------------------------------- #
CHANGE_LABEL = "change in WIS with holiday calendar\n(percentage points, trust mean)"
MODIFIER_COLOR = P.ARM_COLORS["flag"]  # the modifier line of Figure 3d
CONSTANT_COLOR = P.st.ROLE_COLORS["simple_baseline"]


def modifier_cases() -> pd.DataFrame:
    """Holiday cases of H4 with an anonymous trust index (``trust``, 1..18 in order of the trust's
    mean pre-issue contrast) in place of the trust; columns day, j, split, period, gain (A - B),
    change (B - A), contrast (fraction), trust."""
    cases = pd.read_csv(P.ADVANCE / "modifier_cases.csv", parse_dates=["day"])
    roster = pd.read_csv(P.V2 / "roster.csv", usecols=["j", "trust"])
    name = roster.set_index("j").trust.reindex(cases.j).to_numpy()
    assert pd.notna(name).all()
    order = pd.Series(cases.contrast.to_numpy()).groupby(name).mean().sort_values(kind="stable")
    index = {t: i + 1 for i, t in enumerate(order.index)}
    cases["trust"] = [index[t] for t in name]
    cases["change"] = -cases.gain
    return cases


def fit_line(cases: pd.DataFrame) -> np.ndarray:
    """Least-squares intercept and slope of gain on contrast (advance.py's design)."""
    X = np.c_[np.ones(len(cases)), cases.contrast.to_numpy()]
    return np.linalg.lstsq(X, cases.gain.to_numpy(), rcond=None)[0]


def loto(cases: pd.DataFrame) -> pd.DataFrame:
    """One row per held-out trust: sites, cases, mean contrast (%), observed mean change (B - A),
    the mean change predicted by the line fitted without the trust and by the constant gain of the
    other trusts, both errors (mean squared error over the trust's cases, points^2) and the line."""
    rows = []
    for t in sorted(cases.trust.unique()):
        train, test = cases[cases.trust.ne(t)], cases[cases.trust.eq(t)]
        b = fit_line(train)
        pred = b[0] + b[1] * test.contrast.to_numpy()
        const = train.gain.mean()
        rows.append(
            dict(
                trust=int(t),
                sites=int(test.j.nunique()),
                cases=len(test),
                contrast_pct=100.0 * test.contrast.mean(),
                observed=-test.gain.mean(),
                predicted_modifier=-pred.mean(),
                predicted_constant=-const,
                mse_modifier=float(((test.gain.to_numpy() - pred) ** 2).mean()),
                mse_constant=float(((test.gain - const) ** 2).mean()),
                intercept_gain=b[0],
                slope_gain=b[1],
            )
        )
    out = pd.DataFrame(rows)
    out["modifier_better"] = out.mse_modifier < out.mse_constant
    return out


def check_loto(table: pd.DataFrame) -> dict:
    """The H4 numbers of advance.py, reproduced from the case file (asserted equal)."""
    h4 = json.loads((P.ADVANCE / "summary.json").read_text())["H4"]
    mse_mod, mse_const = table.mse_modifier.mean(), table.mse_constant.mean()
    better = int(table.modifier_better.sum())
    np.testing.assert_allclose(mse_mod, h4["lotO_mse_modifier"], rtol=1e-9)
    np.testing.assert_allclose(mse_const, h4["lotO_mse_constant"], rtol=1e-9)
    assert better == h4["trusts_better"] and len(table) == h4["trusts"]
    return dict(mse_modifier=mse_mod, mse_constant=mse_const, trusts_better=better, h4=h4)


# ------------------------------------------------------------------------------------------- #
# Panel b: visit counts at trusts excluded from fitting (2024 cohort)
# ------------------------------------------------------------------------------------------- #
VISIT_ARMS = {  # arm of visit_transfer.py -> display name; fixed order, left to right
    "visits": "visits",
    "week_older": "visits one\nweek older",
    "relative": "visit\ndeviations",
}
VISIT_LABEL = "Change in WIS with visit counts\n(percentage points)"


def visits_by_trust(metric: str = "wis") -> pd.DataFrame:
    """Per recipient trust and visit arm: loss (% of the site's training-month mean import),
    change = arm minus baseline (points) and sites, with an anonymous trust index (1..15 in order
    of the trust's baseline WIS; the source's index is replaced)."""
    t = pd.read_csv(VISITS / "by_trust.csv")
    t = t[t.metric.eq(metric)].copy()
    base = t[t.arm.eq("base")].set_index("trust").loss.sort_values(kind="stable")
    index = {s: i + 1 for i, s in enumerate(base.index)}
    t["trust"] = t.trust.map(index)
    assert t.trust.notna().all()
    return t.sort_values(["arm", "trust"]).reset_index(drop=True)


def trust_bootstrap(values, draws: int = DRAWS, seed: int = SEED):
    """95% percentile interval of a mean over trusts, resampling trusts with replacement."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def visit_aggregates() -> pd.DataFrame:
    """The audit's equal-trust aggregates (period both, WIS) for the four arms."""
    ref = pd.read_csv(AUDIT / "visit_transfer.csv")
    return ref[ref.period.eq("both") & ref.metric.eq("wis")].set_index("arm")


def visit_blocks() -> pd.DataFrame:
    """The audit's moving-block bootstrap of the visits arm minus baseline (WIS rows)."""
    u = pd.read_csv(AUDIT / "visit_uncertainty.csv")
    return u[u.metric.eq("wis")].set_index("block")


# ------------------------------------------------------------------------------------------- #
# Panels c, d: next-day review warning
# ------------------------------------------------------------------------------------------- #
REFERENCE = "large_c32768_flag"  # the comparator of every difference in panel d
# forecast key -> (display name, role, marker, line style). Order: simple to complex, as in
# Figure 2 (``_fig2.MODEL_ORDER``), with the calendar arm of Chronos-3 Large last. Names and roles
# of Figure 2 are reused; the two Chronos-3 Large arms are named by their calendar input. Within
# a role the second model is dashed.
WARNING_MODELS = {
    "climatology": (FIG2_MODELS["climatology"][0], "rule", "D", "--"),
    "weekly_analogue": (FIG2_MODELS["weekly_analogue"][0], "rule", "s", "-"),
    "kde_holiday": (FIG2_MODELS["kde_holiday"][0], "statistical", "s", "-"),
    "lgb_calendar": (FIG2_MODELS["lgb_calendar"][0], "trained", "^", "--"),
    "lgb_long": (FIG2_MODELS["lgb_long"][0], "trained", "s", "-"),
    "large_c32768_none": ("Chronos-3 Large, history only", "foundation", "o", "--"),
    "large_c32768_flag": ("Chronos-3 Large with calendar", "foundation", "o", "-"),
}
WARNING_ORDER = list(WARNING_MODELS)
# Legend entries: lower case except product names, broken so that two fit across a panel.
WARNING_LEGEND = {
    "climatology": "climatology",
    "weekly_analogue": "weekly analogue",
    "kde_holiday": "kernel density,\nwith holiday class",
    "lgb_calendar": "LightGBM,\ncalendar features",
    "lgb_long": "LightGBM,\nlong-history features",
    "large_c32768_none": "Chronos-3 Large,\nhistory only",
    "large_c32768_flag": "Chronos-3 Large\nwith calendar",
}
WARN_LABEL = "Warnings (% of site-days)"
MISSED_LABEL = "Events missed (% of events)"


def wname(key: str) -> str:
    return WARNING_MODELS[key][0]


def wcolor(key: str) -> str:
    return ROLE_COLORS[WARNING_MODELS[key][1]]


def wmarker(key: str) -> str:
    return WARNING_MODELS[key][2]


def wstyle(key: str) -> str:
    return WARNING_MODELS[key][3]


def wwidth(key: str) -> float:
    return P.st.LINEWIDTH["primary" if key == REFERENCE else "secondary"]


def warning_summary() -> dict:
    return json.loads((WARNING / "summary.json").read_text())


def warning_curves() -> pd.DataFrame:
    """Per model and probability threshold: warning rate and share of events missed (fractions).
    Forecast probabilities are confined to [0.05, 0.95], so the threshold 0.05 warns on every
    site-day (``all_days`` = True)."""
    c = pd.read_csv(WARNING / "curves.csv")
    unknown = set(c.model) - set(WARNING_ORDER)
    assert not unknown, f"no display name for {unknown}"
    c["all_days"] = np.isclose(c.warning_rate, 1.0)
    return c


def warning_models_present() -> list:
    """Models of the summary in the fixed order (a model without a forecast file is absent)."""
    present = set(warning_summary()["models"])
    return [k for k in WARNING_ORDER if k in present]


def line_legend(keys):
    from matplotlib.lines import Line2D

    keys = [k for k in WARNING_ORDER if k in set(keys)]
    handles = [
        Line2D([], [], color=wcolor(k), ls=wstyle(k), lw=wwidth(k), dash_capstyle="butt")
        for k in keys
    ]
    return handles, [WARNING_LEGEND[k] for k in keys]
