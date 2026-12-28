"""Is the same site harder to predict on dates flagged as more uncertain?"""

import numpy as np
import pandas as pd
from site_analysis import DEST, NATIVE, PANEL, TEMP, attach_groups, per_case, strata, subsets
from threadpoolctl import threadpool_limits

METRICS = ["crps", "mae", "bias", "coverage", "width", "actual_kw", "predicted_kw"]
MODELS = [NATIVE, "large_c32768_none", "lgb_long_temp", "weekly_analogue"]


def pairs(z):
    # Rank by the mean issued 80% interval width over 48 slots. Use no loss or
    # consumption in ranking. Require two complete dates with distinct widths.
    f = z[(z.n == 48) & ~z.holiday].copy()
    f["month"] = f.day.dt.to_period("M")
    g = f.groupby(["j", "month", "weekday"], sort=True)
    lo = g.width.idxmin().to_numpy()
    hi = g.width.idxmax().to_numpy()
    same = lo == hi
    assert (f.loc[hi, "width"].to_numpy()[~same] > f.loc[lo, "width"].to_numpy()[~same]).all()
    return lo[~same], hi[~same], same.sum()


def summarize(v, scores, source):
    f = scores[source]
    lo, hi, dropped = pairs(f)
    idx = f.loc[lo, "j"].to_numpy()
    assert len(set(idx)) == 77 and not set(lo) & set(hi)
    output = []
    for model in MODELS:
        q = scores[model]
        assert q[["day", "j", "n"]].equals(f[["day", "j", "n"]])
        low, high = [q.loc[ix, METRICS].groupby(idx).mean() for ix in [lo, hi]]
        for dim, label, s in subsets(v):
            if dim not in [
                "all",
                "service",
                "cluster",
                "forecast_width",
                "difficulty",
                "area",
                "chp",
            ]:
                continue
            a, b = low.loc[s.index], high.loc[s.index]
            diff = b - a
            loo = [diff.crps[s.trust != t].mean() for t in s.trust.unique()]
            row = dict(
                source=source,
                model=model,
                dimension=dim,
                category=label,
                sites=len(s),
                trusts=s.trust.nunique(),
                pairs=np.isin(idx, s.index).sum(),
                sites_higher_crps=(diff.crps > 0).sum(),
                median_delta=diff.crps.median(),
                omit_trust_min=min(loo),
                omit_trust_max=max(loo),
            )
            for metric in METRICS:
                row[f"narrow_{metric}"] = a[metric].mean()
                row[f"wide_{metric}"] = b[metric].mean()
                row[f"delta_{metric}"] = diff[metric].mean()
            output.append(row)
    print(source, len(lo), "pairs,", dropped, "groups with no comparison")
    return output


def paired_uncertainty(z, alert, trust):
    """Keep the same sites represented while perturbing shared dates and trusts."""
    block = (z.day - z.day.min()).dt.days.to_numpy() // 14
    _, provider = np.unique(trust, return_inverse=True)
    nt = int(provider.max()) + 1
    nb = int(block.max()) + 1
    rng = np.random.default_rng(413)
    time_weight = rng.exponential(size=(nb, 3999))
    site_weight = rng.exponential(size=(nt, 3999))[provider]
    site_weight /= site_weight.sum(axis=0)
    out = {}
    for metric in ("crps", "mae", "coverage"):
        estimates = []
        for select in [~alert, alert]:
            key = z.j.to_numpy()[select] * nb + block[select]
            weight = np.bincount(key, minlength=77 * nb).reshape(77, nb)[trust.index]
            total = np.bincount(
                key, weights=z[metric].to_numpy()[select], minlength=77 * nb
            ).reshape(77, nb)[trust.index]
            estimates.append((total @ time_weight) / (weight @ time_weight))
        delta = ((estimates[1] - estimates[0]) * site_weight).sum(0)
        out[metric + "_low"], out[metric + "_high"] = np.percentile(delta, [2.5, 97.5])
    return out


def at_issue(v, scores):
    """Freeze a threshold by site and weekday, then evaluate on later dates."""
    earlier = pd.read_parquet(PANEL / "inputs/confirm.parquet")
    ok = earlier.day.between("2024-06-01", "2025-05-30") & ~earlier.clock_change & ~earlier.holiday
    c = earlier.loc[ok].copy()
    assert c.eligible.all()
    q = np.load(PANEL / "forecasts/confirm_d01" / (TEMP + ".npy"), mmap_mode="r")[ok]
    scale = v.scale_kwh.to_numpy()[c.j]
    c["width"] = 100 * (q[:, :, -2] - q[:, :, 1]).mean(1, dtype=float) / scale
    c["predicted_kw"] = 2 * q[:, :, 6].mean(1, dtype=float)
    test = scores[TEMP]
    # On a fully observed day the width in the score table uses all forecast
    # half-hours. Completeness is only a criterion for subsequent verification.
    cases = test.loc[(test.n == 48) & ~test.holiday].copy()
    assert c.day.max() < cases.day.min()
    rows = []
    for metric in ["width", "relative"]:
        for z in [c, cases]:
            if metric == "relative":
                pred = 50 * z.predicted_kw / v.scale_kwh.to_numpy()[z.j]
                z["relative"] = z.width / np.maximum(pred, 5)
        grp = ["j", "weekday"]
        g = c.groupby(grp)[metric]
        assert len(g) == 77 * 7 and g.count().min() >= 10
        limit = g.quantile(0.8).reindex(pd.MultiIndex.from_frame(cases[grp]))
        assert np.isfinite(limit).all()
        alert = cases[metric].to_numpy() > limit.to_numpy()
        for model in MODELS:
            data = scores[model].loc[cases.index]
            assert data.day.equals(cases.day)
            avg = data.groupby([data.j, alert])[METRICS].mean().unstack()
            low, high = (avg.xs(key, axis=1, level=1) for key in [False, True])
            keep = low.crps.notna() & high.crps.notna()
            low, high = low[keep], high[keep]
            diff = high - low
            trust = v.trust.loc[diff.index]
            loo = [diff.crps[trust != t].mean() for t in trust.unique()]
            row = dict(
                threshold=metric,
                model=model,
                sites=len(diff),
                eligible=len(cases),
                flagged=alert.sum(),
                sites_higher_crps=(diff.crps > 0).sum(),
                median_delta=diff.crps.median(),
                omit_trust_min=min(loo),
                omit_trust_max=max(loo),
                min_training_days=g.count().min(),
                paired_days=data.j.isin(diff.index).sum(),
                paired_flagged=(data.j.isin(diff.index) & alert).sum(),
                **paired_uncertainty(data, alert, trust),
            )
            for name in METRICS:
                row[f"ordinary_{name}"] = low[name].mean()
                row[f"flagged_{name}"] = high[name].mean()
            rows.append(row)
    pd.DataFrame(rows).to_csv(DEST / "width_alerts.csv", index=False, float_format="%.8g")


def main():
    d, r, y, h, cc, v, w = strata()
    v = attach_groups(v)
    forecasts = per_case(1, d, r, y, w)
    at_issue(v, forecasts)
    result = pd.DataFrame(
        [row for source in [NATIVE, "lgb_long_temp"] for row in summarize(v, forecasts, source)]
    )
    result.to_csv(DEST / "width_pairs.csv", index=False, float_format="%.8g")
    print(
        result.loc[
            result.dimension == "all",
            [
                "source",
                "model",
                "sites_higher_crps",
                "narrow_crps",
                "wide_crps",
                "narrow_coverage",
                "wide_coverage",
                "narrow_width",
                "wide_width",
                "omit_trust_min",
                "omit_trust_max",
            ],
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
