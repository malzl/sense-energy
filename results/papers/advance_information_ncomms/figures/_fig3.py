"""Shared loaders for Figure 3 (when is advance information useful?), from the frozen outputs of
the advance-information tests (``P.ADVANCE``, written by
``code/scripts/hospital_forecast_v2/advance.py``). No forecast is made or scored here.

Definitions (see ``code/scripts/hospital_forecast_v2/event_scores.py``):
- a case is one site-day at a one-day lead (issue 16:30 the day before); its loss is the mean
  weighted interval score (WIS) over the day's original half-hours divided by the site's fixed
  mean import over the training period (1 June 2023 to 30 March 2025; ``scale_kwh`` of the
  roster), in % ("site-scaled WIS");
- a date's value is the equal-site mean over its cases; an event estimate is the mean over dates,
  with a 95% percentile interval from a bootstrap over holiday periods (Christmas to New Year,
  Easter, each single holiday; 3,999 draws) and the range of leave-one-period-out estimates;
- arm A: Chronos-3 Large reading meter history only; arm B: the same model with the bank-holiday
  indicator as a past and future input; both with all available history up to 32,768
  half-hours. Sign convention of every change in this figure: B minus A (negative = the holiday
  calendar lowers the score, i.e. helps);
- split: confirmatory = the 22 weekday bank holidays from 2 January 2023 to 26 May 2025 (never in
  an earlier comparison); development = the 7 test-year holidays (25 August 2025 to 4 May 2026).
  The day after and the placebo day take the split of their holiday.
"""

import json

import _paper as P
import pandas as pd
from _fig1 import pin_width  # noqa: F401  (re-exported for the panel scripts)

CONFIRM_END = pd.Timestamp("2025-06-01")  # holidays before this date are confirmatory
MIN_DATES = 3  # a labelled-example cell is drawn only with at least this many holiday dates
CHANGE_LABEL = "Change in WIS with holiday calendar\n(percentage points)"


def summary() -> dict:
    return json.loads((P.ADVANCE / "summary.json").read_text())


def h2():
    """The ordinary-day test (H2) of ``summary.json``, or None while it is not written yet."""
    return summary().get("H2")


def holiday_dates() -> pd.DataFrame:
    """One row per weekday bank holiday (29), in date order: day, period, split, wis_a, wis_b
    (equal-site mean site-scaled WIS of arms A and B, %), change (B - A) and the x position of
    the date in panel a (a one-date gap between the confirmatory and the test-year dates)."""
    d = pd.read_csv(P.ADVANCE / "holiday_dates.csv", parse_dates=["day"])
    wide = d.pivot_table(index=["day", "period"], columns="arm", values="v").reset_index()
    wide = wide.rename(columns={P.ARM_A: "wis_a", P.ARM_B: "wis_b"}).sort_values("day")
    wide = wide.reset_index(drop=True)[["day", "period", "wis_a", "wis_b"]]
    wide["split"] = (wide.day < CONFIRM_END).map({True: "confirm", False: "dev"})
    wide["change"] = wide.wis_b - wide.wis_a
    wide["x"] = wide.index + wide.split.eq("dev").astype(int)  # gap before the test year
    return wide


def contrasts() -> pd.DataFrame:
    """Paired event contrasts. Columns a and b of the source are renamed: ``arm_with`` is the
    first arm of the difference, ``arm_without`` the second; ``level_with`` / ``level_without``
    their mean site-scaled WIS (%) and ``bias_*`` the mean bias of the median (% of the
    training-period mean import; positive = forecast above the outcome)."""
    c = pd.read_csv(P.ADVANCE / "contrasts.csv")
    return c.rename(
        columns={
            "a": "arm_with",
            "b": "arm_without",
            "a_level": "level_with",
            "b_level": "level_without",
            "a_bias": "bias_with",
            "b_bias": "bias_without",
        }
    )


def labelled_dose(pooled_only: bool = True) -> pd.DataFrame:
    """Calendar gain (B - A of the same model and history) by the number of earlier weekday bank
    holidays wholly inside the arm's history window at the issue (``seen``: '0', '>=1' when
    pooled, else 0..12 with 12 meaning 12 or more)."""
    d = pd.read_csv(P.ADVANCE / "labelled_dose.csv", dtype={"labelled_holidays_seen": str})
    d["pooled"] = d.pooled.astype(str).str.lower().eq("true")
    d = d.rename(columns={"labelled_holidays_seen": "seen"})
    return (
        d[d.pooled].reset_index(drop=True) if pooled_only else d[~d.pooled].reset_index(drop=True)
    )


def modifier_sites() -> pd.DataFrame:
    """Per site: mean holiday gain A - B (points), mean pre-issue weekday-weekend daytime
    contrast (fraction), with the anonymous site index and group of ``P.v2_panel``."""
    m = pd.read_csv(P.ADVANCE / "modifier_sites.csv")
    _, _, sites = P.v2_panel()
    out = m.merge(sites[["j", "site", "group", "use"]], on="j", how="left", validate="1:1")
    assert out.site.notna().all()
    return out.drop(columns="j").sort_values("site").reset_index(drop=True)


def centre_legend(fig, ax, legend):
    """Centre a bottom legend under the whole panel instead of under the axes: used where long
    row labels push the axes to the right and an axes-centred legend would leave the panel."""
    from matplotlib.transforms import blended_transform_factory

    y = legend.get_bbox_to_anchor().transformed(ax.transAxes.inverted()).y0
    legend.set_bbox_to_anchor(
        (0.5, y), transform=blended_transform_factory(fig.transFigure, ax.transAxes)
    )
    return legend
