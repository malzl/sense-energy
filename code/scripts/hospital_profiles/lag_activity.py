"""Descriptive winter associations with occupied beds. No imputed arrivals or forecast fitting.

Run from repository root with .venv/bin/python code/scripts/hospital_profiles/lag_activity.py
Aggregate outputs only. Registry and issued forecasts come from the Part I cohort.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import linked
import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
from cohort import DATA, OUT

RESULT = OUT / "lags"
CUTOFF = pd.Timestamp("2025-06-01")
KEY = ["date", "ods_code"]
EXPOSURES = ["rain_log", "humidity_pct"]
OUTCOMES = ["occupied_beds", "percent_occupied"]
LAGS = range(4)


def inputs():
    # daily_context writes two unrelated coverage summaries. Keep those in a scratch directory.
    with TemporaryDirectory() as tmp, patch.object(linked, "OUT", Path(tmp)):
        days, roster, _, holiday, clock, weather = linked.daily_context()
    mapping = pd.read_parquet(
        DATA / "interim/nhs_activity_trusts.parquet", columns=["organisation_name", "ods_code"]
    )
    roster = roster.merge(mapping, left_on="trust", right_on="organisation_name", validate="m:1")
    assert len(roster) == 77 and roster.ods_code.nunique() == 18 and roster.ods_code.notna().all()
    assert np.array_equal(roster.j, np.arange(len(roster)))
    return days, roster, holiday, clock, weather


def activity_support(roster, days):
    codes = roster.ods_code.unique()
    ae = pd.read_parquet(DATA / "interim/nhs_activity_ae_monthly.parquet")
    ae = ae[ae.ods_code.isin(codes) & (ae.period < CUTOFF)]
    assert not ae.duplicated(["ods_code", "period"]).any()
    tally = []

    def record(label, frequency, series):
        observed = series.dropna()
        trusts = observed.index.get_level_values("ods_code")
        idx = observed.index.get_level_values("date")
        selected = roster.ods_code.isin(trusts)
        tally.append(
            dict(
                activity=label,
                frequency=frequency,
                first_date=idx.min(),
                last_date=idx.max(),
                dates=idx.nunique(),
                trusts=trusts.nunique(),
                sites_linked=selected.sum(),
                acute_linked=(roster.acute & selected).sum(),
                observed=len(observed),
                positive=observed.gt(0).sum(),
                trusts_reporting_positive=trusts[observed.gt(0)].nunique(),
            )
        )

    # Count months with recorded attendance. The monthly reports cannot identify arrival days.
    aecols = [c for c in ae if c.startswith("a_e_attendances_")]
    assert len(aecols) == 6
    monthly = ae.rename(columns={"period": "date"}).set_index(KEY)[aecols]
    record("A&E attendances", "month", monthly.max(axis=1))

    for sheet in ("A&E Closures", "A&E Diverts"):
        frames = []
        for path in sorted((DATA / "external/uec_sitrep").glob("*.xlsx")):
            if int(path.name[:4]) > CUTOFF.year:
                continue
            book = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                raw = pd.DataFrame(book[sheet].values)
            finally:
                book.close()
            hdr = raw.index[raw[3].eq("Code")].item()
            values = raw[raw[3].isin(codes)].set_index(3)[list(raw.columns[5:])]
            values.columns = pd.to_datetime(raw.iloc[hdr, 5:].values)
            values = values.loc[:, values.columns < CUTOFF]
            values.index.name = "ods_code"
            values.columns.name = "date"
            frames.append(values.T.apply(pd.to_numeric, errors="coerce").stack())
        series = pd.concat(frames)
        assert not series.index.duplicated().any()
        record(sheet, "day", series)
    names = {"ga:total_g_a_beds_occ_d": "occupied_beds", "ga:total_g_a_beds_open": "open_beds"}
    uec = pd.read_parquet(DATA / "interim/uec_sitrep_daily.parquet")
    use = uec.ods_code.isin(codes) & uec.date.lt(CUTOFF)
    assert not uec.loc[use, "measure"].str.contains("attend|arrival", case=False).any()
    beds = (
        uec[use & uec.measure.isin(names)]
        .pivot(index=KEY, columns="measure", values="value")
        .rename(columns=names)
    )
    record("General and acute beds occupied", "day", beds.occupied_beds)
    record("General and acute beds open", "day", beds.open_beds)
    pd.DataFrame(tally).to_csv(RESULT / "activity_sources.csv", index=False, date_format="%Y-%m-%d")
    beds = beds[beds.open_beds.gt(0) & beds.occupied_beds.notna()].copy()
    assert beds.occupied_beds.between(0, beds.open_beds).all()
    beds["percent_occupied"] = 100 * beds.occupied_beds / beds.open_beds
    assert (days == pd.date_range(days.min(), days.max())).all()
    return beds


def rows(days, roster, holiday, clock, weather, beds):
    frames = []
    for code, d in beds.reset_index().groupby("ods_code"):
        idx = roster.loc[roster.ods_code.eq(code), "j"]
        # The weather at monitored sites represents a trust, not its entire catchment.
        met = pd.DataFrame(
            {name: arr[:, idx].mean(axis=1, dtype=float) for name, arr in weather.items()},
            index=days,
        )
        met["rain_log"] = np.log1p(met.precipitation_mm)
        met["temperature_sq"] = met.temperature_c**2
        cols = EXPOSURES + ["temperature_c", "temperature_sq", "net_solar_kwh_m2", "wind_ms"]
        full = pd.concat([met[cols].shift(lag).add_suffix(f"_{lag}") for lag in LAGS], axis=1)
        full = full.loc[~holiday & ~clock & (days < CUTOFF)]
        df = full.join(d.set_index("date")[OUTCOMES], how="inner", validate="1:1").dropna()
        df["month_dow"] = df.index.strftime("%Y-%m-%w")
        df["trust"] = code
        df["acute"] = roster.loc[idx, "acute"].any()
        df["winter"] = df.index.year - (df.index.month < 7).astype(int)
        df.index.name = "date"
        frames.append(df.reset_index())
    panel = pd.concat(frames, ignore_index=True)
    mask = panel.groupby(["trust", "month_dow"]).date.transform("size").ge(2)
    panel = panel[mask].copy()
    assert panel.date.max() < CUTOFF and panel.date.min() >= days[3]
    assert not panel.duplicated(["trust", "date"]).any()
    return panel


def per_trust(df):
    """Residual correlations, conditional on observed calendar cells and weather terms."""
    dates = df.pop("date")
    assert dates.is_monotonic_increasing
    y = df[OUTCOMES]
    z = df[[f"{name}_{lag}" for name in EXPOSURES for lag in LAGS]]
    w = df[
        [
            f"{name}_{lag}"
            for name in ("temperature_c", "temperature_sq", "net_solar_kwh_m2", "wind_ms")
            for lag in LAGS
        ]
    ]
    table = pd.concat([z, y, w], axis=1)
    x = table - table.groupby(df.month_dow).transform("mean")
    assert np.isfinite(x).all().all()
    # Independently verify the partial correlations with an inverse correlation matrix.
    # Include only one outcome at a time to avoid conditioning on the other bed measure.
    crosscheck = {}
    for outcome in OUTCOMES:
        features = [outcome, *z.columns, *w.columns]
        prec = np.linalg.inv(x[features].corr().to_numpy())
        crosscheck[outcome] = dict(
            zip(features, -prec[0] / np.sqrt(prec[0, 0] * np.diag(prec)), strict=True)
        )
    data = []
    for mode in ("calendar", "calendar_weather_joint"):
        for key in z.columns:
            pair = x[[key, *OUTCOMES]].to_numpy()
            if mode == "calendar_weather_joint":
                controls = x.drop(columns=[key, *OUTCOMES]).to_numpy()
                coef, _, rank, _ = np.linalg.lstsq(controls, pair, rcond=None)
                assert rank == controls.shape[1]
                pair = pair - controls @ coef
            corr = np.corrcoef(pair, rowvar=False)[0, 1:]
            assert np.isfinite(corr).all()
            name, lag = key.rsplit("_", 1)
            for outcome, v in zip(OUTCOMES, corr, strict=True):
                if mode == "calendar_weather_joint":
                    np.testing.assert_allclose(v, crosscheck[outcome][key], atol=1e-8)
                data.append(
                    dict(
                        meteorology=name,
                        lag_days=int(lag),
                        activity=outcome,
                        adjustment=mode,
                        corr=v,
                    )
                )
    return pd.DataFrame(data)


def summarise(panel):
    winter_years = sorted(panel.winter.unique())
    rows = []
    for name, use in [
        ("all", panel),
        ("acute trust", panel[panel.acute]),
        ("weekdays", panel[panel.date.dt.dayofweek.lt(5)]),
    ]:
        for omit in [None, *winter_years] if name == "all" else [None]:
            sample = use if omit is None else use.loc[use.winter.ne(omit)]
            series = []
            for _, group in sample.groupby("trust"):
                series.append(per_trust(group.sort_values("date").copy()))
            data = pd.concat(series, ignore_index=True)
            for keys, g in data.groupby(["meteorology", "lag_days", "activity", "adjustment"]):
                v = g["corr"].to_numpy()
                deleted = [np.median(np.delete(v, i)) for i in range(len(v))]
                assert len(v) == sample.trust.nunique()
                rows.append(
                    dict(
                        group=name,
                        omitted_winter_start=str(omit) if omit else "none",
                        meteorology=keys[0],
                        lag_days=keys[1],
                        activity=keys[2],
                        adjustment=keys[3],
                        n_trusts=len(v),
                        dates=sample.date.nunique(),
                        trust_days=len(sample),
                        positive=(v > 0).sum(),
                        median_r=np.median(v),
                        p25=np.quantile(v, 0.25),
                        p75=np.quantile(v, 0.75),
                        drop_trust_min=min(deleted),
                        drop_trust_max=max(deleted),
                    )
                )
    return pd.DataFrame(rows)


def run():
    RESULT.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(3)
    pa.set_io_thread_count(3)
    args = inputs()
    beds = activity_support(args[1], args[0])
    panel = rows(*args, beds)
    periods = panel.groupby("winter").agg(
        start=("date", "min"),
        end=("date", "max"),
        dates=("date", "nunique"),
        trusts=("trust", "nunique"),
        trust_days=("date", "size"),
    )
    periods.to_csv(RESULT / "activity_support.csv", date_format="%Y-%m-%d")
    summary = summarise(panel)
    summary.to_csv(RESULT / "activity_lags.csv", index=False, float_format="%.8g")
    print(periods)
    print(
        summary.query(
            "group=='all' and omitted_winter_start=='none' and adjustment=='calendar_weather_joint'"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    run()
