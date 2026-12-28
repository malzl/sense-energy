"""Day-ahead site scores for the fixed pretest profile groups and continuous axes.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B code/scripts/hospital_profiles/cluster_scores.py
"""

import numpy as np
import pandas as pd
import site_analysis as site
from scipy.stats import rankdata
from site_clusters import DEST, LABELS, load_assignments

FLAG = "large_c32768_flag"
NONE = "large_c32768_none"
AXES = ["cycle_score", "variation_score"]
OUTCOMES = ["crps", "mae", "coverage", "width", "bias", "temperature_gain", "flag_gain"]


def data():
    days, roster, obs, _, _ = site.cohort()
    weather = site.weather(roster, days)
    cases = site.per_case(1, days, roster, obs, weather)
    keys = ["j", "day", "n"]
    for arm in [NONE, FLAG, site.TEMP]:
        pd.testing.assert_frame_equal(cases[arm][keys], cases[site.NATIVE][keys])
    scores = {model: site.average(table) for model, table in cases.items()}
    f = scores[site.NATIVE].copy()
    f["temperature_gain"] = scores[FLAG].crps - scores[site.TEMP].crps
    f["flag_gain"] = scores[NONE].crps - scores[FLAG].crps
    f["trust"] = roster.set_index("j").trust.str.strip()
    f = f.join(load_assignments().set_index("j"), validate="one_to_one")
    assert len(f) == 77 and f.uncertain.sum() == 7 and f.index.tolist() == list(range(77))
    assert f[OUTCOMES + AXES + ["trust", "cluster"]].notna().all().all()
    return f


def summarize(sample, f):
    records = []
    for group in LABELS + ["All sites"]:
        g = f if group == "All sites" else f[f.cluster == group]
        records.append(
            dict(
                sample=sample,
                cluster=group,
                sites=len(g),
                trusts=g.trust.nunique(),
                days=g.days.sum(),
                slots=g.slots.sum(),
                **g[OUTCOMES].mean().to_dict(),
                median_crps=g.crps.median(),
                temperature_better=(g.temperature_gain > 0).sum(),
                flag_better=(g.flag_gain > 0).sum(),
            )
        )
    return records


def estimates(f):
    x = f[AXES].to_numpy() / 10
    y = f[OUTCOMES].to_numpy()
    a = rankdata(np.column_stack([x, y]), axis=0)
    rho = np.corrcoef(a.T)[:2, 2:]
    partial = np.zeros_like(rho)
    for i in [0, 1]:
        aux = np.column_stack([np.ones(len(x)), a[:, 1 - i]])
        z = a[:, [i, *range(2, a.shape[1])]]
        resid = z - aux @ np.linalg.lstsq(aux, z, rcond=None)[0]
        partial[i] = np.corrcoef(resid.T)[0, 1:]
    slopes = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0][1:]
    return np.stack([rho, partial, slopes])


def gradients(sample, f):
    full = estimates(f)
    omit = np.stack([estimates(f[f.trust != t]) for t in f.trust.unique()])
    records = []
    for i, key in enumerate(AXES):
        for j, outcome in enumerate(OUTCOMES):
            row = dict(
                sample=sample, axis=key, outcome=outcome, sites=len(f), trusts=f.trust.nunique()
            )
            for q, name in enumerate(["spearman", "partial_spearman", "joint_slope_per_10"]):
                row[name] = full[q, i, j]
                row[name + "_omit_min"] = omit[:, q, i, j].min()
                row[name + "_omit_max"] = omit[:, q, i, j].max()
            records.append(row)
    return records


def verify(grouped):
    """Cross-check against the ordinary site study if its aggregate tables are present."""
    if not all((site.DEST / k).exists() for k in ["scores.csv", "gains.csv"]):
        return
    full = grouped[grouped["sample"] == "All"].set_index("cluster").loc[LABELS]
    scores = pd.read_csv(site.DEST / "scores.csv")
    ref = (
        scores[
            (scores.dimension == "cluster")
            & (scores.period == "all")
            & (scores.model == site.NATIVE)
            & (scores.lead == 1)
        ]
        .set_index("category")
        .loc[LABELS]
    )
    cols = ["sites", "slots", "days", "crps", "mae", "coverage", "width", "bias"]
    np.testing.assert_allclose(full[cols], ref[cols], rtol=1e-6)
    gains = pd.read_csv(site.DEST / "gains.csv")
    for col, model, base in [("temperature_gain", site.TEMP, FLAG), ("flag_gain", FLAG, NONE)]:
        ref = (
            gains[
                (gains.dimension == "cluster")
                & (gains.subset == "all")
                & (gains.model == model)
                & (gains.reference == base)
            ]
            .set_index("category")
            .loc[LABELS]
        )
        np.testing.assert_allclose(full[col], -ref.delta, rtol=1e-6, atol=1e-7)


def run():
    f = data()
    groups, axes = [], []
    for label, sub in [("All", f), ("Excluding uncertain", f[~f.uncertain])]:
        groups.extend(summarize(label, sub))
        axes.extend(gradients(label, sub))
    tables = {"score_groups": pd.DataFrame(groups), "score_axes": pd.DataFrame(axes)}
    verify(tables["score_groups"])
    DEST.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        assert not table.isna().any().any()
        table.to_csv(DEST / (key + ".csv"), index=False, float_format="%.8g")
        print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
