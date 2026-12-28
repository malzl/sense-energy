"""Descriptive pre-test associations of imports and visits with current and lagged weather."""

import numpy as np
import pandas as pd
from cohort import cohort
from lag_residuals import DAILY, EVENT, LAGS, OUT, controls
from linked import ATTRIBUTION, paired_days, source
from threadpoolctl import threadpool_limits


def observations():
    d, r, y, h, clock = cohort()
    v = np.full((len(d), len(r)), np.nan)
    days, _, _, paired, _ = paired_days()
    ids = r.site.isin(source()[-1].index)
    v[np.ix_(d.get_indexer(days), np.flatnonzero(ids))] = paired[:, :, 0]
    np.testing.assert_allclose(
        y[d.year == 2024][:, :, ids].sum(1)[np.isfinite(paired[:, :, 1])],
        paired[:, :, 1][np.isfinite(paired[:, :, 1])],
    )
    use = (d >= "2023-06-01") & (d < "2025-06-01") & ~clock
    yi = y.sum(1)
    i, j = np.where(use[:, None] & np.isfinite(yi))
    c = pd.DataFrame(
        dict(
            day=d[i],
            j=j,
            site=r.site.to_numpy()[j],
            acute=r.acute.to_numpy()[j],
            trust=r.trust.str.strip().to_numpy()[j],
            holiday=h[i],
            weekday=d.weekday[i],
            visits=v[i, j],
            imports=yi[i, j],
            afternoon=y[:, 28:36, :].sum(1)[i, j],
        )
    )
    assert len(c) == 52858 and c.visits.count() == 7856
    cols = ["t_mean", "solar_kwh_m2", "wind_mean", "precip_mm", "snow_mm_we", "rh_mean"]
    w = pd.read_parquet(DAILY, columns=["date", "site_code", *cols]).set_index(
        ["site_code", "date"], verify_integrity=True
    )
    for lag in LAGS:
        idx = pd.MultiIndex.from_arrays([c.site, c.day - np.timedelta64(lag, "D")])
        part = w.reindex(idx).set_axis(c.index)
        assert np.isfinite(part.to_numpy()).all()
        part["rain_mm"] = (part.precip_mm - part.snow_mm_we).clip(lower=0)
        c = c.join(part.add_suffix(f"_{lag}"))
    return c


def estimate(c, group, measure):
    c = c.reset_index(drop=True)
    y = 100 * (c[measure] / c.groupby("j")[measure].transform("mean") - 1)
    local, common = controls(c)
    keys = [(k, i) for k in EVENT for i in LAGS]
    cols = [c[f"{k}_{i}"].to_numpy(dtype=float) for k, i in keys]
    events = np.column_stack([x >= EVENT[k] for (k, _), x in zip(keys, cols, strict=True)])
    continuous = np.column_stack(
        [
            np.log1p(v) / np.log(11) if k == "rain_mm" else v / (10 if k == "rh_mean" else 1)
            for (k, _), v in zip(keys, cols, strict=True)
        ]
    )
    # equal site weights. Allow arbitrary within-fortnight correlation shared by all sites.
    block = ((c.day - c.day.min()).dt.days // 14).to_numpy()
    idx = list(c.groupby("j").indices.values())
    trust = np.array([c.trust.iloc[i[0]] for i in idx])
    rows = []
    for name, x in [("threshold", events), ("transform", continuous)]:
        raw = np.column_stack([y, x, common])
        bgrams = np.zeros((block.max() + 1, raw.shape[1], raw.shape[1]))
        grams = []
        for i in idx:
            sub = raw[i]
            z = local[i]
            res = sub - z @ np.linalg.lstsq(z, sub, rcond=1e-10)[0]
            grams.append(res.T @ res / len(i))
            for k in np.unique(block[i]):
                v = res[block[i] == k]
                bgrams[k] += v.T @ v / len(i)
        grams = np.stack(grams)
        g = grams.sum(0)
        np.testing.assert_allclose(g, bgrams.sum(0), atol=1e-7)
        assert np.linalg.matrix_rank(g[1:, 1:]) == g.shape[0] - 1
        inv = np.linalg.inv(g[1:, 1:])
        beta = inv @ g[1:, 0]
        scores = bgrams[:, 1:, 0] - bgrams[:, 1:, 1:] @ beta
        deltas = scores @ inv.T
        errors = np.sqrt((deltas**2).sum(0) * len(scores) / (len(scores) - 1))
        loo = []
        for t in np.unique(trust):
            subset = grams[trust != t].sum(0)
            loo.append(np.linalg.lstsq(subset[1:, 1:], subset[1:, 0], rcond=1e-10)[0])
        for a, (k, lag) in enumerate(keys):
            vv = events[:, a]
            rows.append(
                dict(
                    group=group,
                    measure=measure,
                    design=name,
                    variable=k,
                    lag_days=lag,
                    sites=len(idx),
                    trusts=len(np.unique(trust)),
                    days=len(c),
                    event_days=vv.sum(),
                    event_dates=c.day[vv].nunique(),
                    event_blocks=len(np.unique(block[vv])),
                    coefficient=beta[a],
                    se_14d=errors[a],
                    lower=beta[a] - 1.96 * errors[a],
                    upper=beta[a] + 1.96 * errors[a],
                    omit_trust_min=np.min(loo, axis=0)[a],
                    omit_trust_max=np.max(loo, axis=0)[a],
                )
            )
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        c = observations()
        records = []
        for group, frame in [("all", c), ("acute", c[c.acute]), ("linked", c[c.visits.notna()])]:
            for measure in ["imports", "visits"] if group == "linked" else ["imports", "afternoon"]:
                records.extend(estimate(frame, group, measure))
        result = pd.DataFrame(records)
        result["attribution"] = ATTRIBUTION
        result.to_csv(OUT / "observed.csv", index=False, float_format="%.8g")
        print(
            result.query("group=='all' and measure=='imports'")[
                ["design", "variable", "lag_days", "event_dates", "coefficient", "lower", "upper"]
            ]
            .round(2)
            .to_string(index=False)
        )
