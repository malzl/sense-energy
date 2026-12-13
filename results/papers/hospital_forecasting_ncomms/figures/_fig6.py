"""Shared computations for the panels of Figure 6 (where the forecasts fail, how sites differ).

Per-site scores of Chronos-3 Large (zero-shot, meter history only, 32,768 half-hours of context)
from the archived native-quantile forecasts, two descriptors of each site from the training
period, and whole-trust bootstrap helpers. Nothing here trains or forecasts; no site, trust or
postcode leaves this module except as a join key inside a script.

Definitions
- Site-scaled CRPS: the sum of the CRPS over a site's scored test readings divided by the sum of
  those readings, in % (the CRPS in % of the site's mean import on the scored readings). The mean
  over the 77 sites is the ``site_ncrps`` of the scorecard (checked here).
- Week-to-week change: weekly mean import for the Monday-to-Sunday weeks of the training period
  (1 June 2023 to 30 March 2025, wall-clock time; weeks with at least 80% of their half-hours
  read); the median absolute change between consecutive weeks, in % of the median weekly mean.
- Weekend drop: 100 x (1 - mean import on Saturdays and Sundays / mean import on Mondays to
  Fridays) in the training period, bank holidays left out, wall-clock time.
- Intervals: 3,999 draws of whole trusts with replacement (the sites of a trust share weather and
  management), 2.5th and 97.5th percentiles; draws in which a statistic is undefined are skipped.
"""

import _paper as P
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DRAWS, SEED = 3999, 20261211
MODEL = "large_c32768"
#: Marker of a site without and with on-site combined heat and power (CHP).
PLANT_MARKERS = {False: "o", True: "D"}
PLANT_NAMES = {False: "no on-site CHP", True: "on-site CHP"}


def site_scores(lead: int = 1) -> pd.DataFrame:
    """One row for each of the 77 sites: site_code, readings, ncrps (%), nmae (%) and cover80 (%)
    of Chronos-3 Large at ``lead`` days, on the 239,703 scored readings of the benchmark."""
    from design import load
    from engineered_scores import SitePanel
    from uncertainty import crps

    _, keys, arrays = load("main")
    test = keys[keys.split.eq("test")].reset_index(drop=True)
    with np.load(P.STUDY / f"chronos3/native/d{lead:02d}/{MODEL}.npz") as pack:
        rows, levels, forecast = pack["row"], pack["levels"], pack["forecast"]
    panel = SitePanel(test.iloc[rows], arrays)
    q = forecast[panel.mask]
    level = list(np.round(levels, 6))
    lo, med, hi = (q[:, level.index(p)] for p in (0.1, 0.5, 0.9))
    volume, count = panel.total.sum(axis=0), panel.n.sum(axis=0)
    out = pd.DataFrame(
        {
            "site_code": panel.names,
            "readings": count.astype(int),
            "ncrps": 100 * panel.collect(crps(panel.y, q, levels)).sum(axis=0) / volume,
            "nmae": 100 * panel.collect(np.abs(med - panel.y)).sum(axis=0) / volume,
            "cover80": 100 * panel.collect((lo <= panel.y) & (panel.y <= hi)).sum(axis=0) / count,
        }
    )
    card = P.scores().query("model == @MODEL and lead == @lead").iloc[0]
    assert out.readings.sum() == card.rows == 239703 and len(out) == 77
    assert np.isclose(out.ncrps.mean(), card.site_ncrps, atol=1e-6)
    return out


def site_features() -> pd.DataFrame:
    """One row for each site: site_code, week_change_pct, its mean-based variant and
    weekend_drop_pct (training period)."""
    y, _ = P.panel()
    train = y.loc[P.TRAIN[0] : f"{P.TRAIN[1]} 23:30"]
    weekly = train.resample("W-SUN").mean().where(train.resample("W-SUN").count() >= 0.8 * 336)
    change = 100 * weekly.diff().abs().median() / weekly.median()
    change_mean = 100 * weekly.diff().abs().mean() / weekly.mean()  # a check on the median
    weekend = train.index.dayofweek >= 5
    holiday = train.index.normalize().isin(P.bank_holidays())
    drop = 100 * (1 - train[weekend & ~holiday].mean() / train[~weekend & ~holiday].mean())
    out = pd.DataFrame(
        {"week_change_pct": change, "week_change_mean_pct": change_mean, "weekend_drop_pct": drop}
    )
    return out.rename_axis("site_code").reset_index()


def sites(lead: int = 1) -> pd.DataFrame:
    """The site table of the paper with the scores and the training-period descriptors."""
    table = P.site_table().merge(site_scores(lead), on="site_code", validate="one_to_one")
    return table.merge(site_features(), on="site_code", validate="one_to_one")


def trust_interval(frame: pd.DataFrame, stat, draws: int = DRAWS, seed: int = SEED):
    """``stat(frame)`` and its 95% interval over draws of whole trusts (column ``trust``).
    Returns (estimate, lower, upper, skipped draws)."""
    rng = np.random.default_rng(seed)
    codes, inverse = np.unique(frame["trust"].to_numpy(), return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(codes))]
    values = []
    for _ in range(draws):
        pick = rng.integers(0, len(codes), len(codes))
        value = stat(frame.iloc[np.concatenate([members[k] for k in pick])])
        if np.isfinite(value):
            values.append(value)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return float(stat(frame)), float(lo), float(hi), draws - len(values)


def rank_correlation(x: str, y: str = "ncrps"):
    """A statistic for :func:`trust_interval`: Spearman's rank correlation of two columns."""

    def stat(frame):
        return spearmanr(frame[x], frame[y]).statistic if len(frame) > 2 else np.nan

    return stat
