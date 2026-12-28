"""Part I. Same-day relationships between observed daily visits and grid imports in 2024.

Use only the 23 uniquely linked sites and paired complete days. Compare within-site
Pearson correlations on a common sample, before and after calendar and weather
adjustment. Resample calendar months jointly across sites and refit the adjustments.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B code/scripts/hospital_profiles/activity_matched.py
"""

import numpy as np
import pandas as pd
from cohort import DATA, OUT, PANEL
from linked import ATTRIBUTION, paired_days, source
from threadpoolctl import threadpool_limits

WEATHER = ["t_mean", "t_squared", "warm", "solar_kwh_m2", "rh_mean", "wind_mean", "log_rain"]
CELL = ["j", "month", "weekday"]
DRAWS = 3999
SEED = 20261213


def observations():
    dates, holiday, clock, paired, _ = paired_days()
    r = pd.read_csv(PANEL / "roster.csv").sort_values("j")
    r = r[r.site.isin(source()[-1].index)]
    assert len(r) == 23 and r.trust.str.strip().nunique() == 11
    i, j = np.where(np.isfinite(paired).all(2))
    assert not clock[i].any() and dates.equals(pd.date_range("2024-01-01", "2024-12-31"))
    f = pd.DataFrame(
        dict(
            j=j,
            site=r.site.to_numpy()[j],
            trust=r.trust.str.strip().to_numpy()[j],
            day=dates[i],
            month=dates.month[i],
            weekday=dates.weekday[i],
            holiday=holiday[i],
            visits=paired[i, j, 0],
            imports=paired[i, j, 1],
        )
    )
    assert (
        len(f) == 7856 and (~f.holiday).sum() == 7691 and f[["visits", "imports"]].min().min() > 0
    )
    w = pd.read_parquet(
        DATA / "interim/weather_daily.parquet",
        columns=[
            "date",
            "site_code",
            "t_mean",
            "solar_kwh_m2",
            "rh_mean",
            "wind_mean",
            "precip_mm",
            "snow_mm_we",
        ],
        filters=[
            ("date", ">=", dates[0]),
            ("date", "<=", dates[-1]),
            ("site_code", "in", r.site.tolist()),
        ],
        use_threads=False,
    )
    f = f.merge(
        w,
        how="left",
        left_on=["day", "site"],
        right_on=["date", "site_code"],
        validate="one_to_one",
    )
    f["t_squared"] = f.t_mean**2
    f["warm"] = (f.t_mean - 18).clip(lower=0)
    f["log_rain"] = np.log1p((f.precip_mm - f.snow_mm_we).clip(lower=0))
    assert np.isfinite(f[WEATHER].to_numpy()).all()
    return f


def match(f):
    return f[f.groupby(CELL).visits.transform("size") >= 2].copy()


def statistics(f, adjustment, transform):
    """Monthly cross-products for exact month resampling and a direct least-squares check."""
    use_weather = adjustment == "calendar_weather"
    variables = ["visits", "imports"] + (WEATHER if use_weather else [])
    a = f[variables].astype(float)
    if transform == "log":
        a[["visits", "imports"]] = np.log(a[["visits", "imports"]])
    if adjustment in ["calendar", "calendar_weather"]:
        # Month resampling replicates or removes WHOLE cells, so these means do not change.
        a = a - a.groupby([f[key] for key in CELL]).transform("mean")
    else:
        a = a - a.groupby(f.j).transform("mean")
    # A site can have no warm weekend dates. The all-zero hinge then drops out.
    scale = a.groupby(f.j).transform("std")
    assert (scale[["visits", "imports"]] > 0).all().all()
    a = a / scale.where(scale > 1e-12, 1)
    assert np.isfinite(a.to_numpy()).all()
    z = a.to_numpy()
    if adjustment == "weekday":
        z = np.column_stack([z, np.eye(7)[f.weekday.to_numpy()]])
    elif adjustment == "raw":
        z = np.column_stack([z, np.ones(len(f))])
    months = np.sort(f.month.unique())
    m = np.searchsorted(months, f.month)
    g = np.zeros((23, len(months), z.shape[1], z.shape[1]))
    np.add.at(g, (f.j.to_numpy(), m), z[:, :, None] * z[:, None, :])
    direct = []
    for j, idx in f.groupby("j").indices.items():
        assert j == len(direct)
        x = z[idx, 2:]
        y = z[idx, :2]
        errors = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        direct.append(np.corrcoef(errors.T)[0, 1])
    return g, np.array(direct)


def correlations(grams, weights):
    """Refit both regressions using the weighted cross-products within each site."""
    a = (weights @ grams.transpose(1, 0, 2, 3).reshape(len(weights[0]), -1)).reshape(
        len(weights), len(grams), *grams.shape[-2:]
    )
    residual = a[:, :, :2, :2].copy()
    if a.shape[-1] > 2:
        cross = a[:, :, 2:, :2]
        inverse = np.linalg.pinv(a[:, :, 2:, 2:], rcond=1e-12, hermitian=True)
        residual -= cross.swapaxes(-1, -2) @ inverse @ cross
    a, b = residual[:, :, 0, 0], residual[:, :, 1, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = residual[:, :, 0, 1] / np.sqrt(a * b)
    return np.where((a > 1e-8) & (b > 1e-8) & (np.abs(r) <= 1), r, np.nan)


def summarize(f, sample, adjustment, transform="levels"):
    grams, direct = statistics(f, adjustment, transform)
    n = grams.shape[1]
    result = correlations(grams, np.ones((1, n)))[0]
    np.testing.assert_allclose(result, direct, atol=1e-9)
    assert np.all(np.abs(result) <= 1)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    # A common set of month draws preserves co-movement across sites.
    boot = np.concatenate([correlations(grams, b).mean(1) for b in np.array_split(weights, 16)])
    valid = np.isfinite(boot)
    assert valid.sum() > 0.99 * DRAWS
    month = correlations(grams, 1 - np.eye(n)).mean(1)
    trust = f.groupby("j").trust.first().to_numpy()
    loo = [result[trust != u].mean() for u in np.unique(trust)]
    size = f.groupby("j").size()
    assert len(result) == len(size) == 23 and len(loo) == 11
    return dict(
        sample=sample,
        adjustment=adjustment,
        transform=transform,
        sites=len(size),
        trusts=len(loo),
        dates=f.day.nunique(),
        months=n,
        site_days=len(f),
        min_site_days=size.min(),
        max_site_days=size.max(),
        positive=(result > 0).sum(),
        mean_r=result.mean(),
        median_r=np.median(result),
        p25_r=np.quantile(result, 0.25),
        p75_r=np.quantile(result, 0.75),
        month_draws=valid.sum(),
        month_low=np.quantile(boot[valid], 0.025),
        month_high=np.quantile(boot[valid], 0.975),
        omit_month_min=month.min(),
        omit_month_max=month.max(),
        omit_trust_min=min(loo),
        omit_trust_max=max(loo),
        attribution=ATTRIBUTION,
    )


def run():
    full = observations()
    ordinary = full[~full.holiday]
    common = match(ordinary)
    assert len(common) == 7666 and common.groupby(CELL).size().min() == 2
    rows = [summarize(full, "All complete", "raw"), summarize(ordinary, "Non-holiday", "raw")]
    for model in ["raw", "weekday", "calendar", "calendar_weather"]:
        rows.append(summarize(common, "Matched", model))
    for label, subset in [
        ("Weekdays", common[common.weekday < 5]),
        ("Without December", common[common.month < 12]),
    ]:
        rows.append(summarize(subset, label, "calendar_weather"))
    rows.append(summarize(common, "Matched", "calendar_weather", "log"))
    result = pd.DataFrame(rows)
    assert result.notna().all().all() and result.attribution.eq(ATTRIBUTION).all()
    result.to_csv(OUT / "activity_matched.csv", index=False, float_format="%.8g")
    print(result.drop(columns="attribution").round(4).to_string(index=False))
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
