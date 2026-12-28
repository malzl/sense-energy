"""Retrospective associations of CAMS forecasts with measured imports and linked visits.

Call run(d, r, fields) with cohort dates, roster and daily forecast arrays. Only
aggregate results are saved. Site-specific calendar and weather controls follow pollen.py.
"""

import numpy as np
import pandas as pd
from cohort import OUT
from lag_observed import observations
from linked import ATTRIBUTION
from scipy.stats import t as student
from threadpoolctl import threadpool_limits

DEST = OUT / "air"
SPECIES = ("pm25", "pm10", "no2", "o3", "so2", "co")
START = pd.Timestamp("2023-06-01")
STOP = pd.Timestamp("2025-06-01")
WINDOWS = ((0, 0), (1, 3))
LAGS = ((0, 0), (1, 1), (2, 2), (3, 3))


def exposures(d, values, c, windows):
    """Standardize each time window over common pretest forecast dates, separately by site."""
    t = d.get_indexer(c.day)
    j = c.j.to_numpy()
    assert t.min() >= 3
    lagged = np.full((4, *values.shape), np.nan)
    for lag in range(4):
        lagged[lag, lag:] = values[: len(d) - lag]
    keep = (d >= START) & (d < STOP) & np.isfinite(lagged).all((0, 2))
    if keep.sum() < 30:
        return None, None
    level = values[keep].mean(0)
    higher = level > np.median(level)
    cols = []
    for lo, hi in windows:
        v = lagged[lo : hi + 1].mean(0)
        sd = v[keep].std(0, ddof=1)
        z = np.divide(v - v[keep].mean(0), sd, out=np.full_like(v, np.nan), where=sd > 0)
        cols.append(z[t, j])
    return np.column_stack(cols), higher


def weather(c, expanded):
    cols = []
    for lag in range(4):
        temp = c[f"t_mean_{lag}"].to_numpy()
        cols.extend([temp, np.log1p(c[f"rain_mm_{lag}"].to_numpy())])
        if lag == 0 or expanded:
            cols.extend(
                [
                    temp**2,
                    np.maximum(0, temp - 18),
                    c[f"solar_kwh_m2_{lag}"],
                    c[f"wind_mean_{lag}"],
                    c[f"rh_mean_{lag}"],
                ]
            )
    return np.column_stack(cols)


def prepare(c, metric, x, expanded, regional=None):
    """Partial out site by weekday by year-month means, then site-specific weather slopes."""
    keep = np.isfinite(x[c.index]).all(1) & c[metric].notna().to_numpy()
    f = c.loc[keep].copy()
    f["month"] = f.day.dt.to_period("M")
    keys = ["j", "month", "weekday"]
    f = f[f.groupby(keys)[metric].transform("size") >= 2]
    f = f[f.groupby("j")[metric].transform("size") >= 40]
    if f.empty:
        return None
    y = 100 * (f[metric] / f.groupby("j")[metric].transform("mean") - 1)
    controls = weather(f, expanded)
    if regional is not None:
        controls = np.column_stack([controls, regional[f.index]])
        assert np.isfinite(controls).all()
    raw = pd.DataFrame(np.column_stack([y, x[f.index], controls]), index=f.index)
    dat = (raw - raw.groupby([f[k] for k in keys]).transform("mean")).to_numpy()
    n = x.shape[1] + 1
    blocks = ((f.day - START).dt.days // 14).to_numpy()
    block_n = (STOP - START).days // 14 + 1
    sites = f.j.unique()
    gram = np.zeros((len(sites), block_n, n, n))
    for pos, (j, idx) in enumerate(f.groupby("j", sort=False).indices.items()):
        assert sites[pos] == j
        z, a = dat[idx, :n], dat[idx, n:]
        v = z - a @ np.linalg.lstsq(a, z, rcond=1e-10)[0]
        np.add.at(gram[pos], blocks[idx], (v[:, :, None] * v[:, None, :]) / len(idx))
    return f, sites, gram


def estimate(prepared, subset):
    if prepared is None:
        return None
    f, sites, grams = prepared
    take = subset[sites]
    sample = f[f.j.isin(sites[take])]
    trusts = sample.drop_duplicates("j").trust.to_numpy()
    np.testing.assert_array_equal(sample.j.unique(), sites[take])
    if take.sum() < 5 or len(np.unique(trusts)) < 3:
        return None
    bysite = grams[take].sum(1)
    bytime = grams[take].sum(0)
    full = bysite.sum(0)
    np.testing.assert_allclose(full, bytime.sum(0), atol=1e-7)
    active = bytime[:, 1:, 1:].trace(axis1=1, axis2=2) > 0
    if active.sum() < 8 or np.linalg.cond(full[1:, 1:]) > 1e8:
        return None

    def solve(g):
        return np.linalg.solve(g[1:, 1:], g[1:, 0])

    beta = solve(full)
    score = bytime[:, 1:, 0] - bytime[:, 1:, 1:] @ beta
    influence = np.linalg.solve(full[1:, 1:], score.T).T
    np.testing.assert_allclose(influence.sum(0), 0, atol=1e-7)
    omit = {u: solve(bysite[trusts != u].sum(0)) for u in np.unique(trusts)}
    return beta, influence, active, omit, sample


def rows(model, group, metric, keys, left, right=None):
    """For disjoint subgroups, subtract calendar-aligned block influences before squaring."""
    if left is None:
        return []
    beta, influence, active, omit, f = left
    if right is not None:
        b2, i2, a2, o2, f2 = right
        assert set(f.j).isdisjoint(f2.j)
        f = pd.concat([f, f2])
        omit = {u: omit.get(u, beta) - o2.get(u, b2) for u in set(omit) | set(o2)}
        beta = beta - b2
        influence = influence - i2
        active = active | a2
    loo = np.stack(list(omit.values()))
    blocks = active.sum()
    se = np.sqrt((influence**2).sum(0) * blocks / (blocks - 1))
    critical = student.ppf(0.975, blocks - 1)
    p = 2 * student.sf(np.abs(beta / se), blocks - 1)
    return [
        dict(
            model=model,
            group=group,
            outcome=metric,
            pollutant=name,
            from_lag=lo,
            to_lag=hi,
            sites=f.j.nunique(),
            trusts=f.trust.nunique(),
            dates=f.day.nunique(),
            days=len(f),
            first=f.day.min().date(),
            last=f.day.max().date(),
            blocks=blocks,
            estimate=beta[i],
            se_14d=se[i],
            approx_low=beta[i] - critical * se[i],
            approx_high=beta[i] + critical * se[i],
            p_approx=p[i],
            omit_trust_min=loo[:, i].min(),
            omit_trust_max=loo[:, i].max(),
        )
        for i, (name, lo, hi) in enumerate(keys)
    ]


def analyse(d, r, fields, unique=None):
    """In-memory analysis. The primary models each contain just one pollutant."""
    assert d.equals(pd.date_range(d[0], d[-1])) and r.j.tolist() == list(range(77))
    c = observations()
    dates_off = pd.DatetimeIndex(c.day[c.holiday].unique())
    near = pd.DatetimeIndex(
        np.concatenate([(dates_off + pd.offsets.Day(lag)).to_numpy() for lag in range(-3, 4)])
    )
    c = c[~c.holiday & c.weekday.lt(5)].reset_index(drop=True)
    ordinary = c.loc[~c.day.isin(near)]
    assert np.array_equal(r.site.to_numpy()[c.j], c.site)
    assert c.day.min() >= START and c.day.max() < STOP
    allsites = np.ones(len(r), bool)
    acute = r.acute.to_numpy(dtype=bool)
    results = []
    joint = []
    joint_keys = []
    for name in SPECIES:
        val = np.asarray(fields[name], dtype=float)
        assert val.shape == (len(d), len(r)) and not np.isinf(val).any()
        x, higher = exposures(d, val, c, WINDOWS)
        if x is None:
            continue
        keys = [(name, *w) for w in WINDOWS]
        joint.append(x)
        joint_keys.extend(keys)
        separate, _ = exposures(d, val, c, LAGS)
        if unique is not None:
            area = np.broadcast_to(val[:, unique].mean(1, keepdims=True), val.shape)
            regional, _ = exposures(d, area, c, WINDOWS)
        paired_index = None
        for metric in ["imports", "visits"]:
            label = "all" if metric == "imports" else "linked"
            main = prepare(c, metric, x, False)
            groups = {
                label: allsites,
                "acute": acute,
                "other": ~acute,
                "higher": higher,
                "lower": ~higher,
            }
            fitted = {group: estimate(main, mask) for group, mask in groups.items()}
            for group, fit in fitted.items():
                results.extend(rows("single", group, metric, keys, fit))
            for a, b in [("acute", "other"), ("higher", "lower")]:
                if fitted[a] is not None and fitted[b] is not None:
                    results.extend(
                        rows("contrast", a + "_minus_" + b, metric, keys, fitted[a], fitted[b])
                    )
            if metric == "imports":
                pair = prepare(c[c.visits.notna()], metric, x, False)
                paired_index = None if pair is None else pair[0].index
                results.extend(rows("single", "linked", metric, keys, estimate(pair, allsites)))
            elif main is not None:
                np.testing.assert_array_equal(main[0].index, paired_index)
            else:
                assert paired_index is None
            extra = prepare(c, metric, x, True)
            results.extend(rows("extended_weather", label, metric, keys, estimate(extra, allsites)))
            far = prepare(ordinary, metric, x, False)
            results.extend(rows("away_holidays", label, metric, keys, estimate(far, allsites)))
            if unique is not None:
                loc = prepare(c, metric, x, False, regional)
                results.extend(rows("adjust_shared", label, metric, keys, estimate(loc, allsites)))
            daily = prepare(c, metric, separate, False)
            results.extend(
                rows(
                    "daily_lags",
                    label,
                    metric,
                    [(name, *w) for w in LAGS],
                    estimate(daily, allsites),
                )
            )
    if len(joint) == len(SPECIES):
        for metric, label in [("imports", "all"), ("visits", "linked")]:
            p = prepare(c, metric, np.column_stack(joint), False)
            results.extend(rows("joint", label, metric, joint_keys, estimate(p, allsites)))
    result = pd.DataFrame(results)
    if result.empty:
        raise ValueError("No supported pretest window for air associations")
    # Two families of approximate Holm adjustments. Other sensitivities are descriptive.
    primary = result.model.eq("single") & (
        (result.group == "all") | (result.outcome.eq("visits") & result.group.eq("linked"))
    )
    result["p_holm"] = np.nan
    for use in [primary, result.model.eq("contrast")]:
        order = result.loc[use, "p_approx"].sort_values()
        result.loc[order.index, "p_holm"] = np.minimum(
            1, np.maximum.accumulate(order.to_numpy() * np.arange(len(order), 0, -1))
        )
    result["attribution"] = ATTRIBUTION
    return result


def run(d, r, fields, unique=None):
    """Publish aggregate coefficients and support. d and r must follow cohort() order."""
    with threadpool_limits(limits=1):
        result = analyse(d, r, fields, unique=unique)
    DEST.mkdir(exist_ok=True, parents=True)
    result.to_csv(DEST / "associations.csv", index=False, float_format="%.8g")
    return result
