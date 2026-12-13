"""Loaders shared by the panels of Figure 3 and by Table 2 (the benchmark ladder).

Only what more than one panel needs, so that the panels agree: the scorecard of the 13 models, the
site-level scores behind it and paired differences with their intervals.

Site-scaled score of one site: its summed loss (CRPS, or absolute error of the median) over its
summed import on the scored readings, in %. The scorecard value is the mean over the 77 sites. The
site-level values come from the archived sums of each model (25 date blocks of 14 days by 77 sites,
``proper_scores/dXX/<model>_blocks.npz``) and the summed import of the common test panel
(``SitePanel``): no forecast is re-run. A paired interval resamples the 25 date blocks jointly
across sites (999 draws, seed of ``SitePanel``), exactly as the archived ``paired.csv``.
"""

from functools import cache

import _paper as P
import numpy as np
import pandas as pd

LABEL = "Site-scaled CRPS (% of site demand)"
# Legend entries are lower case; product names keep their capitals.
LEGEND_NAMES = {
    "last_reading": "last reading",
    "climatology": "site climatology",
    "weekly_persistence": "weekly persistence",
    "seasonal_ema": "seasonal average",
    "seasonal_sarima": "seasonal ARIMA",
}


def legend_name(model):
    return LEGEND_NAMES.get(model, P.MODELS[model][0])


def color(model):
    return P.ROLE_COLORS[P.MODELS[model][1]]


def scorecard():
    """Scorecard rows of the 13 models: one row for each model and lead, checked for the sample."""
    scores = P.scores()
    scores = scores[scores.model.isin(P.MODELS) & scores.lead.isin(P.LEADS)]
    if not (scores.rows.eq(239703) & scores.sites.eq(77) & scores.dates.eq(69)).all():
        raise ValueError("The models were not scored on the same readings")
    if len(scores) != len(P.MODELS) * len(P.LEADS) or scores.duplicated(["model", "lead"]).any():
        raise ValueError("Missing or repeated model and lead in the scorecard")
    return scores


@cache
def site_panel():
    """The common test panel: 239,703 scored readings, 77 sites, 69 dates, 25 date blocks."""
    from design import load
    from engineered_scores import SitePanel

    _, keys, arrays = load("main")
    test = keys.loc[keys.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test, arrays)
    if (len(panel.y), panel.ns, panel.dates, panel.nb) != (239703, 77, 69, 25):
        raise ValueError("The test panel differs from the benchmark")
    return panel


@cache
def blocks(model, lead):
    """Summed CRPS and absolute error of one model: {metric: array of 25 blocks by 77 sites}."""
    with np.load(P.SCORES / f"d{lead:02d}/{model}_blocks.npz") as archive:
        return {name: archive[name] for name in archive.files}


def site_index():
    """Anonymous index (1 to 77, in order of mean import) of each site of the panel, in its order."""
    table = P.site_table().set_index("site_code")
    return table.loc[site_panel().names, "site"].to_numpy()


def site_scores(model, lead, metric="site_ncrps"):
    """Site-scaled score of each of the 77 sites (%), in the order of ``site_index``."""
    panel = site_panel()
    values = 100 * blocks(model, lead)[metric].sum(axis=0) / panel.total.sum(axis=0)
    check = P.scores().query("model == @model and lead == @lead")[metric].item()
    if not np.isclose(values.mean(), check, rtol=1e-8):
        raise ValueError(f"Site scores of {model} at {lead} days do not give the scorecard value")
    return values


def paired(model, reference, lead, metric="site_ncrps"):
    """Model minus reference, in points, with the 95% interval from 14-day date blocks."""
    panel = site_panel()
    a, b = blocks(model, lead)[metric], blocks(reference, lead)[metric]
    (row,) = panel.compare({metric: a}, {metric: b})
    lower = int(((a - b).sum(axis=0)[panel.active] < 0).sum())
    return dict(model=model, reference=reference, lead=lead, **row, sites_with_lower_loss=lower)


def paired_table(pairs, leads=(1, 14), metric="site_ncrps"):
    return pd.DataFrame([paired(m, r, k, metric) for m, r in pairs for k in leads])
