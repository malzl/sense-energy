"""Stage 1 only. Descriptive weather associations and the overlap of two summer forecasts."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from cohort import DATA, OUT
from linked import daily_context


def seasonality(dates, y, hol, clock):
    """Keep the same sites, with at least one complete weekday in each calendar month."""
    take = (dates >= "2023-06-01") & (dates < "2025-06-01") & (dates.weekday < 5) & ~hol & ~clock
    totals = pd.DataFrame(y[take].sum(1), index=dates[take])
    by_month = totals.groupby(totals.index.month).mean()
    common = by_month.notna().all()
    values = 100 * by_month.loc[:, common] / totals.loc[:, common].mean()
    result = values.quantile([0.25, 0.5, 0.75], axis=1).T
    result.columns = ["lower", "median", "upper"]
    result["sites"] = common.sum()
    result["days"] = totals.loc[:, common].groupby(totals.index.month).count().sum(1)
    result.to_csv(OUT / "seasonality.csv", index_label="month", float_format="%.8g")


def weather_screen(dates, r, y, hol, clock, met):
    # Residualise within site and calendar cell before looking at associations.
    choose = (dates >= "2023-06-01") & (dates < "2025-06-01") & (dates.weekday < 5) & ~hol & ~clock
    labels = dates.strftime("%Y-%m-%w")
    power = y.sum(1)
    groups = np.where(r.acute, "Acute", np.where(r.inpatient, "Other inpatient", "Other clinical"))
    values = []
    summaries = []
    for j in r.j:
        take = choose & np.isfinite(power[:, j])
        v = pd.DataFrame({key: x[take, j] for key, x in met.items()}, dtype=float)
        v["import"] = power[take, j]
        assert v.notna().all().all()
        v["temp_sq"] = v.temperature_c**2
        v["rain_log"] = np.log1p(v.precipitation_mm)
        idx = labels[take]
        paired = v.groupby(idx)["import"].transform("size") >= 2
        within = (v - v.groupby(idx).transform("mean")).loc[paired]
        raw = v.loc[paired]
        cols = ["temperature_c", "temp_sq"]
        x = within[cols].to_numpy()
        residual = within.to_numpy() - x @ np.linalg.lstsq(x, within.to_numpy(), rcond=None)[0]
        np.testing.assert_allclose(residual.T @ x, 0, atol=2e-6)
        for label, table in [
            ("raw", raw),
            ("calendar", within),
            ("calendar and temperature", pd.DataFrame(residual, columns=v.columns)),
        ]:
            for key in [
                "temperature_c",
                "net_solar_kwh_m2",
                "humidity_pct",
                "wind_ms",
                "rain_log",
                "cloud_pct",
            ]:
                if key == "temperature_c" and label == "calendar and temperature":
                    continue
                values.append(
                    dict(
                        group=groups[j],
                        variable=key,
                        adjustment=label,
                        corr=table[key].corr(table["import"]),
                        cases=len(table),
                    )
                )
    df = pd.DataFrame(values)
    assert np.isfinite(df["corr"]).all()
    for group in ["All", *sorted(set(groups))]:
        for (variable, mode), block in df[(df.group == group) | (group == "All")].groupby(
            ["variable", "adjustment"]
        ):
            q = block["corr"].quantile([0.25, 0.5, 0.75]).to_numpy()
            summaries.append(
                dict(
                    group=group,
                    variable=variable,
                    adjustment=mode,
                    sites=len(block),
                    days=block.cases.sum(),
                    positive=(block["corr"] > 0).sum(),
                    lower=q[0],
                    median=q[1],
                    upper=q[2],
                )
            )
    pd.DataFrame(summaries).to_csv(
        OUT / "weather_associations.csv", index=False, float_format="%.8g"
    )


def summer_weather(r):
    # Forecast distributions for 06–18 UTC, a fixed daytime period inside each UK summer day.
    # An average across sites is built for each member before member quantiles.
    rows = []
    for year in [2024, 2025]:
        for day in pd.date_range(f"{year}-06-01", f"{year}-08-31"):
            issue = pd.Timestamp(day.value - 86_400_000_000_000, unit="ns")
            path = DATA / "external/weather/ifs_ens/sites" / issue.strftime("%Y%m%dT00z.parquet")
            f = pq.read_table(
                path,
                columns=[
                    "step_hours",
                    "site_code",
                    "member",
                    "valid_time",
                    "run_time",
                    "ssrd",
                    "t2m",
                ],
                filters=[("step_hours", "in", [30, 36, 42]), ("site_code", "in", r.site.tolist())],
            ).to_pandas()
            assert f.run_time.eq(issue.tz_localize("UTC")).all()
            assert ((f.valid_time - f.run_time) == pd.to_timedelta(f.step_hours, unit="h")).all()
            assert not f.duplicated(["step_hours", "site_code", "member"]).any()
            assert len(f) == len(r) * 51 * 3 and f.member.nunique() == 51
            temp = (
                f.pivot(index=["site_code", "member"], columns="step_hours", values="t2m") - 273.15
            )
            temp = (temp[30] + 2 * temp[36] + temp[42]) / 4
            solar = f.pivot(index=["site_code", "member"], columns="step_hours", values="ssrd")
            solar = (solar[42] - solar[30]) / 3.6e6
            assert (
                np.isfinite(temp).all() and np.isfinite(solar).all() and solar.between(0, 14).all()
            )
            row = dict(date=day, sites=len(r), members=51)
            for k, vec in [("temperature_c", temp), ("downward_kwh_m2", solar)]:
                q = vec.groupby("member").mean().quantile([0.1, 0.5, 0.9])
                row.update({k + s: v for s, v in zip(["_p10", "", "_p90"], q, strict=True)})
            rows.append(row)
    data = pd.DataFrame(rows)
    assert len(data) == 184 and data.date.is_unique
    data.to_csv(OUT / "summer_weather.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    d, r, y, h, c, m = daily_context()
    seasonality(d, y, h, c)
    weather_screen(d, r, y, h, c, m)
    summer_weather(r)
