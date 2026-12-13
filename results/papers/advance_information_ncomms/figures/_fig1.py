"""Shared definitions for Figure 1 (what is being metered), read from the v2 panel only.

All quantities are within-site ratios or levels from the two pre-test years
(``P.PRETEST``: 1 June 2023 to 31 May 2025), so the figure uses no information from the test year.
Sites carry only their anonymous index (``site``, 1..77 in order of pre-test mean import).

Definitions (local wall-clock time; slot k is the half-hour starting k x 30 min after midnight):
- day kinds: weekday = Monday to Friday that is not a bank holiday; Saturday; Sunday; bank
  holiday = a weekday bank holiday in England. The four clock-change days of the pre-test years
  (all Sundays) are left out of every profile.
- profile of a site and day kind: mean import in each of the 48 slots over the pre-test days of
  that kind, using the original readings that exist (no infilling).
- weekday mean: the mean of the site's 48-slot weekday profile (its mean weekday import per
  half-hour). Profiles in panel c are % of this.
- weekend daytime reduction: 100 x (1 - weekend / weekday), the weekend profile pooling Saturdays
  and Sundays, both profiles averaged over 08:00 to 18:00 (slots 16 to 35).
- night floor: mean of the weekday profile over 00:00 to 05:00 (slots 0 to 9), % of the
  weekday mean.
"""

import _paper as P
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

DAYTIME = slice(16, 36)  # 08:00 to 18:00
NIGHT = slice(0, 10)  # 00:00 to 05:00
WEEKEND = ("Saturday", "Sunday")


def pin_width(fig):
    """Keep the exported panel at its full nominal width: the tight crop of the export would
    otherwise give the panels of one row different widths and, once LaTeX sets them to one width,
    different scales. An invisible full-width line does it."""
    fig.add_artist(Line2D([0, 1], [0.5, 0.5], transform=fig.transFigure, alpha=0.0, linewidth=0))


def load():
    """(kwh, days, sites) of ``P.v2_panel`` with the site axis ordered by the anonymous index
    (column k holds site k + 1) and ``sites`` indexed by that index."""
    kwh, days, sites = P.v2_panel()
    order = np.argsort(sites.site.to_numpy())
    sites = sites.iloc[order].set_index("site")
    assert (sites.index.to_numpy() == np.arange(1, len(sites) + 1)).all()
    return kwh[:, :, order], days, sites


def nanmean(a, axis):
    """Mean of the readings that exist; NaN where there is none (no warning)."""
    n = np.isfinite(a).sum(axis=axis)
    return np.where(n > 0, np.nansum(a, axis=axis) / np.maximum(n, 1), np.nan)


def kind_profiles(kwh, days, period=None):
    """Mean 48-slot profile of each site for each day kind and for the weekend (Saturdays and
    Sundays pooled), in kWh per half-hour: dict name -> array (48, sites). ``period`` is a boolean
    mask over days (default: the pre-test years); clock-change days are always left out."""
    keep = (days.pretest if period is None else period) & ~days.clock_change
    out = {}
    for kind in P.DAY_KINDS:
        out[kind] = nanmean(kwh[(keep & days.kind.eq(kind)).to_numpy()], axis=0)
    out["weekend"] = nanmean(kwh[(keep & days.kind.isin(WEEKEND)).to_numpy()], axis=0)
    return out


def relative_profiles(kwh, days, period=None):
    """``kind_profiles`` in % of each site's weekday mean (the mean of its weekday profile)."""
    prof = kind_profiles(kwh, days, period)
    scale = prof["weekday"].mean(axis=0, keepdims=True)
    return {name: 100.0 * p / scale for name, p in prof.items()}


def rhythm(kwh, days, sites, period=None):
    """Weekend daytime reduction and night floor of each site (% as defined above)."""
    rel = relative_profiles(kwh, days, period)
    day_weekday = rel["weekday"][DAYTIME].mean(axis=0)
    day_weekend = rel["weekend"][DAYTIME].mean(axis=0)
    return pd.DataFrame(
        {
            "weekend_reduction_pct": 100.0 * (1.0 - day_weekend / day_weekday),
            "night_floor_pct": rel["weekday"][NIGHT].mean(axis=0),
        },
        index=sites.index,
    )


def day_counts(kwh, days, period=None):
    """Number of pre-test days of each kind that enter the profiles (any reading at any site),
    and for each site the fewest days with a reading in any slot of a kind."""
    keep = (days.pretest if period is None else period) & ~days.clock_change
    counts = {kind: int((keep & days.kind.eq(kind)).sum()) for kind in P.DAY_KINDS}
    fewest = {}
    for kind in P.DAY_KINDS:
        sel = kwh[(keep & days.kind.eq(kind)).to_numpy()]
        fewest[kind] = int(np.isfinite(sel).sum(axis=0).min())
    return counts, fewest
