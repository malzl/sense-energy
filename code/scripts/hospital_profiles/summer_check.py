"""Descriptive robustness of afternoon imports versus temperature on ordinary summer days."""

import numpy as np
import pandas as pd
from cohort import OUT
from linked import day_ahead
from site_analysis import strata
from threadpoolctl import threadpool_limits


def estimate(days, y, weather, keep, name):
    """Residualize at the site, within calendar month-year and weekday."""
    idx = np.flatnonzero(keep)
    calendar = days[idx].strftime("%Y-%m-%w")
    z = pd.DataFrame(np.column_stack([weather[idx], y[idx]]))
    g = z.groupby(calendar)
    ok = g[0].transform("size") >= 2
    if ok.sum() < 30:
        return []
    centered = (z - g.transform("mean"))[ok].to_numpy()
    source = weather.shape[1]
    ref = z[ok].to_numpy()[:, source:].mean(0)
    out = []
    for controls, n in [("Calendar", 1), ("Calendar and weather", source)]:
        beta, _, rank, _ = np.linalg.lstsq(centered[:, :n], centered[:, source:], rcond=None)
        assert rank == n
        rate = 100 * beta[0] / ref
        out.append(
            dict(
                sample=name,
                adjustment=controls,
                days=int(ok.sum()),
                daily=rate[0],
                afternoon=rate[1],
                night=rate[2],
                difference=rate[1] - rate[2],
            )
        )
    return out


def run():
    d, r, y, h, cc, v, w = strata()
    issued = day_ahead(d, r)
    base = d.year.isin([2023, 2024]) & d.month.isin([6, 7, 8]) & (d.weekday < 5) & ~cc & ~h
    # A sensitivity that identifies the hottest continuous week at each site in each
    # year using *all* summer calendar dates and ERA5, before looking at imports.
    records = []
    for j in v.j:
        temp = w["t_mean"][:, j]
        hot = np.zeros(len(d), dtype=bool)
        for year in [2023, 2024]:
            summer = np.flatnonzero((d.year == year) & d.month.isin([6, 7, 8]))
            rolling = np.convolve(temp[summer], np.ones(7) / 7, "valid")
            start = summer[rolling.argmax()]
            hot[start : start + 7] = True
        total = y[:, :, j].sum(1)
        use = base & np.isfinite(total)
        target = np.column_stack([total, y[:, 28:36, j].sum(1), y[:, :12, j].sum(1)])
        for label, weather in [
            (
                "Issued",
                np.column_stack(
                    [
                        issued[k][:, j]
                        for k in [
                            "temperature_c",
                            "net_solar_kwh_m2",
                            "humidity_pct",
                            "wind_ms",
                            "precipitation_mm",
                        ]
                    ]
                ),
            ),
            (
                "ERA5",
                np.column_stack(
                    [
                        w[k][:, j]
                        for k in ["t_mean", "solar_kwh_m2", "rh_mean", "wind_mean", "precip_mm"]
                    ]
                ),
            ),
        ]:
            weather = np.asarray(weather, float)
            weather[:, -1] = np.log1p(weather[:, -1])
            for name, keep in [
                ("Pooled", use),
                ("2023", use & (d.year == 2023)),
                ("2024", use & (d.year == 2024)),
                ("Omit hottest weeks", use & ~hot),
            ]:
                for row in estimate(d, target, weather, keep, name):
                    records.append(
                        dict(j=j, group=v.service[j], trust=v.trust[j], source=label, **row)
                    )
    f = pd.DataFrame(records)
    out = []
    for (source, group, adjustment), g in f.groupby(["source", "group", "adjustment"]):
        yearly = g.pivot(index="j", columns="sample", values="afternoon")[["2023", "2024"]].dropna()
        for name, z in g.groupby("sample"):
            omit = [z[z.trust != t].afternoon.median() for t in z.trust.unique()]
            out.append(
                dict(
                    source=source,
                    group=group,
                    adjustment=adjustment,
                    sample=name,
                    sites=len(z),
                    trusts=z.trust.nunique(),
                    days=z.days.sum(),
                    daily=z.daily.median(),
                    afternoon=z.afternoon.median(),
                    night=z.night.median(),
                    difference=z.difference.median(),
                    positive_afternoon=(z.afternoon > 0).sum(),
                    higher_afternoon=(z.difference > 0).sum(),
                    omit_trust_min=min(omit),
                    omit_trust_max=max(omit),
                    both_years=len(yearly),
                    positive_afternoon_both=(yearly > 0).all(1).sum(),
                )
            )
    result = pd.DataFrame(out)
    ref = pd.read_csv(OUT / "seasonal_slopes.csv").query("season=='Summer' & period=='Pooled'")
    result.to_csv(OUT / "summer_check.csv", index=False, float_format="%.8g")
    for mode, adj in [("Calendar", "Calendar"), ("With weather", "Calendar and weather")]:
        original = ref[ref.adjustment == mode].set_index("group")
        check = result.loc[
            (result.source == "Issued")
            & (result["sample"] == "Pooled")
            & (result.adjustment == adj)
        ].set_index("group")
        np.testing.assert_allclose(
            check.loc[original.index, "daily"], original["median"], atol=2e-6
        )
    print(result.loc[result.group == "Acute"].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
