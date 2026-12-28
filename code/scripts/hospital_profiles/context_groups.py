"""Part I. Compare weather and electricity profiles without reading forecast errors."""

import numpy as np
import pandas as pd
from cohort import OUT
from linked import day_ahead
from site_analysis import strata
from site_clusters import load_clusters
from threadpoolctl import threadpool_limits

AXES = [
    "service",
    "area",
    "chp",
    "cluster",
    "rain_climate",
    "humidity",
    "temperature",
    "wind",
    "sunlight",
]


def groups(v):
    yield "all", "All", v
    for axis in AXES:
        for label, frame in v.groupby(axis):
            yield axis, label, frame


def temperature(d, y, work, t, label):
    # The same calendar strata, slots, and dates for the issued and ERA5 temperatures.
    result = []
    temp = np.full((len(d), y.shape[2]), np.nan)
    temp[work] = t[work]
    for season, months in [("Summer", [6, 7, 8]), ("Winter", [12, 1, 2])]:
        choose = work & d.month.isin(months)
        for j in range(y.shape[2]):
            mask = choose & np.isfinite(y[:, :, j]).all(1)
            if mask.sum() < 30:
                continue
            x = temp[mask, j]
            energy = y[mask, :, j]
            df = pd.DataFrame(
                dict(
                    temperature=x,
                    day=energy.sum(1),
                    afternoon=energy[:, 28:36].sum(1),
                    night=energy[:, :12].sum(1),
                )
            )
            assert np.isfinite(df).all().all()
            by = df.groupby(d[mask].strftime("%Y-%m-%w"))
            keep = by.day.transform("size") >= 2
            if keep.sum() < 30:
                continue
            v = df[keep]
            z = (df - by.transform("mean"))[keep]
            t0 = z.temperature.to_numpy()
            coeff = 100 * (t0 @ z[["day", "afternoon", "night"]].to_numpy()) / (t0 @ t0)
            coeff /= v[["day", "afternoon", "night"]].mean().to_numpy()
            result.append(
                dict(
                    j=j,
                    season=season,
                    source=label,
                    days=len(v),
                    day=coeff[0],
                    afternoon=coeff[1],
                    night=coeff[2],
                )
            )
    return pd.DataFrame(result)


def describe(v, y, d, hist, h, work):
    # Every daily value uses all 48 original readings.
    complete = np.isfinite(y).all(1)
    profile = np.where(complete[:, None, :], y, np.nan)
    day = profile[:, 16:36, :].mean(1)
    base = np.nanmean(day[work], axis=0)
    common = np.nanmean(profile[work], axis=0)
    v["daytime_kw"] = 2 * base
    v["weekend_drop"] = 100 * (1 - np.nanmean(day[hist & (d.weekday >= 5)], axis=0) / base)
    v["holiday_drop"] = 100 * (1 - np.nanmean(day[hist & h], axis=0) / base)
    v["weekday_kwh"] = common.sum(0)
    v["night_share"] = 100 * common[:12].sum(0) / common.sum(0)
    v["coverage"] = 100 * complete[hist].mean(axis=0)
    daily = profile.sum(1)
    v["cv"] = 100 * np.nanstd(daily[work], 0) / np.nanmean(daily[work], 0)
    allrows = []
    stats = [
        "daytime_kw",
        "weekday_kwh",
        "night_share",
        "weekend_drop",
        "holiday_drop",
        "coverage",
        "cv",
        "rain_mm_y",
    ]
    for axis, name, f in groups(v):
        row = dict(
            dimension=axis,
            category=name,
            sites=len(f),
            trusts=f.trust.nunique(),
            acute=(f.service == "Acute").sum(),
            unknown_chp=(f.chp == "Unknown").sum(),
            chp=(f.chp == "Reported units").sum(),
            areas=f.floor_m2.count(),
            median_area=f.floor_m2.dropna().median() if f.floor_m2.notna().any() else np.nan,
        )
        for metric in stats:
            row[metric] = f[metric].median()
            row[metric + "_p25"] = f[metric].quantile(0.25)
            row[metric + "_p75"] = f[metric].quantile(0.75)
        allrows.append(row)
    result = pd.DataFrame(allrows)
    ref = pd.read_csv(OUT / "calendar_summary.csv")
    service = result[result.dimension == "service"].set_index("category")
    for group, key in [("Weekend", "weekend_drop"), ("Bank holiday", "holiday_drop")]:
        comp = ref[ref.calendar == group].set_index("group").drop_pct
        np.testing.assert_allclose(service.loc[comp.index, key], comp, rtol=1e-6)
    result.to_csv(OUT / "context_groups.csv", index=False, float_format="%.8g")


def analyse(d, r, y, h, cc, v, w):
    near = load_clusters()
    np.testing.assert_array_equal(near.j, v.j)
    v["cluster"] = near.cluster
    hist = (d >= "2023-06-01") & (d < "2025-06-01") & ~cc
    work = hist & ~h & (d.weekday < 5)
    describe(v, y, d, hist, h, work)
    met = day_ahead(d, r)
    slopes = pd.concat(
        [
            temperature(d, y, work, t, label)
            for label, t in [("Issued", met["temperature_c"]), ("ERA5", w["t_mean"])]
        ]
    )
    ref = pd.read_csv(OUT / "seasonal_slopes.csv")
    ref = ref[(ref.period == "Pooled") & (ref.adjustment == "Calendar")]
    result = []
    for source, f in slopes.groupby("source"):
        for axis, label, s in groups(v):
            part = f[f.j.isin(s.index)]
            for window in ["day", "afternoon", "night"]:
                wide = part.pivot(index="j", columns="season", values=window)
                paired = wide.dropna()
                if len(paired) < 5:
                    continue
                warm, cold = paired.Summer, paired.Winter
                gaps = warm - cold
                trust = v.trust.loc[paired.index]
                omit = (
                    [gaps[trust != k].median() for k in trust.unique()]
                    if trust.ne(trust.iloc[0]).any()
                    else [np.nan]
                )
                result.append(
                    dict(
                        source=source,
                        dimension=axis,
                        category=label,
                        hours=window,
                        sites=len(s),
                        summer_sites=wide.Summer.count(),
                        winter_sites=wide.Winter.count(),
                        paired_sites=len(paired),
                        paired_trusts=trust.nunique(),
                        summer_all=wide.Summer.median(),
                        winter_all=wide.Winter.median(),
                        summer_paired=warm.median(),
                        winter_paired=cold.median(),
                        positive_summer=(warm > 0).sum(),
                        negative_winter=(cold < 0).sum(),
                        positive_summer_negative_winter=((warm > 0) & (cold < 0)).sum(),
                        paired_difference=gaps.median(),
                        higher_in_summer=(gaps > 0).sum(),
                        omit_min=min(omit),
                        omit_max=max(omit),
                    )
                )
    z = pd.DataFrame(result)
    sel = z.query("dimension=='service' & source=='Issued' & hours=='day'").set_index("category")
    for season, k in [("Summer", "summer_all"), ("Winter", "winter_all")]:
        b = ref[ref.season == season].set_index("group")
        np.testing.assert_allclose(b["median"], sel.loc[b.index, k], atol=2e-6)
    z.to_csv(OUT / "context_temperature.csv", index=False, float_format="%.8g")
    print(
        z.loc[
            z.dimension.isin(["all", "service"]) & z.hours.eq("day"),
            [
                "source",
                "category",
                "paired_sites",
                "summer_paired",
                "winter_paired",
                "positive_summer_negative_winter",
                "higher_in_summer",
                "paired_difference",
                "omit_min",
                "omit_max",
            ],
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        analyse(*strata())
