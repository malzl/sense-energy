"""Shared loaders for the rhythm-of-operation thread (lighting, plant start-up, Christmas, school
holidays, night floor).

Readings: the site import of ``processed/elec/site/wide_raw.parquet`` (kWh per half-hour),
times two for kW, with every half-hour masked where a contributing meter's reading is estimated
or interpolated (``research_scope/meter_replay.original_readings``, the forecast panel's rule).

Time stamps. The stored stamps carry a UTC label but are the local wall clock (Europe/London):
on all four spring-forward days in the record (2023-2026), 92-94% of meters (all 134 sites)
hold interpolated readings at stored 01:00 and 01:30 - the local hour that does not exist that
night - and nowhere else; and the site profiles do not move against the stored stamps at the
clock changes, while national demand (true UTC) moves by an hour. So the stored stamp is read
as the local clock here (``STORED_IS_LOCAL``), and ERA5 (true UTC) is converted to it.
``timestamp_check()`` repeats the test.

Sun times: NOAA solar-position equations (no pvlib), checked against London on 21 December
(about 08:04 and 15:53 UTC).

Site table: ``hospital_forecast/main/site_factors/sites.csv`` (134 sites: use, CHP, trust,
latitude and longitude, certificate shares) plus floor areas of the estates returns.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "code/data"
INTERIM = DATA / "interim"
OUT = ROOT / "results/experiments/drivers/rhythm"
CACHE = OUT / "cache"
SITE_FACTORS = ROOT / "results/experiments/hospital_forecast/main/site_factors"
TZ = "Europe/London"
DRAWS = 3999
SEED = 20261209
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*singleton fixed effect.*")
warnings.filterwarnings("ignore", message=".*dropped due to multicollinearity.*")
BAD_SUPPLY = ("aggregate_supply", "partial_supply", "chp_mismatch")
USE_ORDER = (
    "acute inpatient",
    "community inpatient",
    "mental health",
    "non-inpatient",
    "other or unknown",
)

sys.path.insert(0, str(ROOT / "code/scripts/research_scope"))
sys.path.insert(0, str(ROOT / "code/src"))


# ------------------------------------------------------------------------------------------
# Readings
# ------------------------------------------------------------------------------------------


def load_kw() -> pd.DataFrame:
    """Half-hourly kW of each site (UTC index), estimated or interpolated readings masked."""
    cache = CACHE / "kw_strict.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from meter_replay import original_readings

    raw = pd.read_parquet(DATA / "processed/elec/site/wide_raw.parquet")
    strict, _, _, _ = original_readings(DATA, raw)
    kw = pd.DataFrame(2.0 * strict, index=raw.index, columns=raw.columns).where(lambda x: x >= 0)
    CACHE.mkdir(parents=True, exist_ok=True)
    kw.to_parquet(cache)
    return kw


STORED_IS_LOCAL = True


def local_clock(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive local wall-clock times of the stored meter stamps."""
    if STORED_IS_LOCAL:
        return index.tz_localize(None) if index.tz is not None else index
    return index.tz_convert(TZ).tz_localize(None)


def utc_to_local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive local wall-clock times of true UTC stamps (ERA5)."""
    return index.tz_convert(TZ).tz_localize(None)


def local_frame(kw: pd.DataFrame) -> pd.DataFrame:
    """Long frame of site, local date, local slot (0-47 from local midnight) and kW."""
    local = local_clock(kw.index)
    date = local.normalize()
    slot = local.hour * 2 + local.minute // 30
    frame = kw.copy()
    frame.index = pd.MultiIndex.from_arrays([date, slot], names=["date", "slot"])
    frame = frame[~frame.index.duplicated(keep="first")]
    return frame


def day_slot_cube(kw: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex, pd.Index]:
    """kW as an array (local date, local slot, site) with NaN where missing."""
    frame = local_frame(kw)
    dates = frame.index.get_level_values("date").unique().sort_values()
    full = pd.MultiIndex.from_product([dates, range(48)], names=["date", "slot"])
    cube = frame.reindex(full).to_numpy("float64").reshape(len(dates), 48, frame.shape[1])
    return cube, dates, frame.columns


# ------------------------------------------------------------------------------------------
# Sites
# ------------------------------------------------------------------------------------------


def site_table() -> pd.DataFrame:
    sites = pd.read_csv(SITE_FACTORS / "sites.csv")
    sites["trust"] = sites.trust.fillna("unknown " + sites.site_code).str.strip()
    sites["use"] = sites["use"].fillna("other or unknown")
    meta = pd.read_parquet(INTERIM / "sites.parquet").set_index("site_code")
    sites["gia_m2"] = sites.site_code.map(meta.site_gross_internal_area)
    sites["occupied_m2"] = sites.site_code.map(meta.occupied_floor_area)
    for tag in ("2023_24", "2024_25", "2025_26"):
        eric = (
            pd.read_parquet(INTERIM / f"eric_{tag}_site.parquet")
            .drop_duplicates("site_code")
            .set_index("site_code")
        )
        sites[f"led_{tag}"] = sites.site_code.map(eric.led_pct)
        solar = eric[["solar_generated_kwh", "solar_consumed_kwh", "third_party_solar_kwh"]]
        sites[f"solar_{tag}"] = sites.site_code.map(solar.fillna(0).sum(axis=1))
        sites[f"gia_{tag}"] = sites.site_code.map(eric.gia_m2)
        if tag == "2024_25":
            sites["site_type"] = sites.site_code.map(eric.site_type)
    # Floor area: the estates return first (latest year with a value), the site register next.
    area = sites[["gia_2025_26", "gia_2024_25", "gia_2023_24", "gia_m2"]]
    sites["floor_m2"] = area.where(area > 0).bfill(axis=1).iloc[:, 0]
    sites["is_chp"] = sites.chp.eq("on-site generation")
    # On-site solar in any estates return (REPD lists none of these sites as operational).
    sites["has_pv"] = sites[["solar_2023_24", "solar_2024_25", "solar_2025_26"]].gt(0).any(axis=1)
    sites["supply_ok"] = ~sites.coverage_flag.isin(BAD_SUPPLY)
    return sites


# ------------------------------------------------------------------------------------------
# Sun (NOAA solar calculator equations)
# ------------------------------------------------------------------------------------------


def sun_times(dates, lat, lon, zenith=90.833):
    """Sunrise and sunset in minutes after 00:00 UTC of each date (arrays broadcast).

    ``zenith`` 90.833 degrees is the visible sunset with refraction; 96 gives civil dusk.
    """
    d = pd.DatetimeIndex(dates)
    jd = d.to_julian_date().to_numpy()[:, None] + 0.5 - np.asarray(lon, float)[None, :] / 360
    lat = np.radians(np.asarray(lat, float))[None, :]
    lon = np.asarray(lon, float)[None, :]
    jc = (jd - 2451545.0) / 36525.0
    mean_long = np.mod(280.46646 + jc * (36000.76983 + jc * 0.0003032), 360)
    anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    m = np.radians(anom)
    centre = (
        np.sin(m) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2 * m) * (0.019993 - 0.000101 * jc)
        + np.sin(3 * m) * 0.000289
    )
    omega = np.radians(125.04 - 1934.136 * jc)
    app_long = np.radians(mean_long + centre - 0.00569 - 0.00478 * np.sin(omega))
    obliq0 = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    obliq = np.radians(obliq0 + 0.00256 * np.cos(omega))
    decl = np.arcsin(np.sin(obliq) * np.sin(app_long))
    y = np.tan(obliq / 2) ** 2
    l0 = np.radians(mean_long)
    eq_time = 4 * np.degrees(
        y * np.sin(2 * l0)
        - 2 * ecc * np.sin(m)
        + 4 * ecc * y * np.sin(m) * np.cos(2 * l0)
        - 0.5 * y**2 * np.sin(4 * l0)
        - 1.25 * ecc**2 * np.sin(2 * m)
    )
    cos_ha = np.cos(np.radians(zenith)) / (np.cos(lat) * np.cos(decl)) - np.tan(lat) * np.tan(decl)
    ha = np.degrees(np.arccos(np.clip(cos_ha, -1, 1)))
    noon = 720 - 4 * lon - eq_time
    return noon - 4 * ha, noon + 4 * ha


def check_sun():
    rise, set_ = sun_times(["2025-12-21"], [51.5074], [-0.1278])
    rise, set_ = float(rise[0, 0]), float(set_[0, 0])
    assert abs(rise - (8 * 60 + 3.5)) < 2.5 and abs(set_ - (15 * 60 + 53)) < 2.5, (rise, set_)
    return rise, set_


def utc_offset_minutes(dates) -> np.ndarray:
    """Local clock minus UTC (0 or 60 minutes) at local noon of each date."""
    stamps = pd.DatetimeIndex(dates).tz_localize("UTC") + pd.Timedelta(hours=12)
    local = stamps.tz_convert(TZ)
    return (
        (local.tz_localize(None) - stamps.tz_localize(None)).total_seconds().to_numpy() / 60
    ).astype(float)


def clock_changes(start="2022-12-01", end="2026-06-01") -> pd.DataFrame:
    """Dates (local) of the first full day after each clock change, with its direction."""
    days = pd.date_range(start, end, freq="D")
    off = utc_offset_minutes(days)
    jumps = np.flatnonzero(np.diff(off) != 0) + 1
    return pd.DataFrame(
        {
            "change_day": days[jumps],
            "kind": np.where(off[jumps] > off[jumps - 1], "spring", "autumn"),
        }
    )


# ------------------------------------------------------------------------------------------
# Weather
# ------------------------------------------------------------------------------------------


def hourly_temperature(sites) -> pd.DataFrame:
    """ERA5 2 m temperature (degC), hourly UTC index, one column per site."""
    cache = CACHE / "t2m_hourly.parquet"
    if cache.exists():
        t = pd.read_parquet(cache)
        if set(sites) <= set(t.columns):
            return t[list(sites)]
    w = pd.read_parquet(
        INTERIM / "weather_reanalysis.parquet",
        columns=["site_code", "datetime", "t2m"],
        filters=[("site_code", "in", list(sites))],
    )
    t = w.pivot_table(index="datetime", columns="site_code", values="t2m") - 273.15
    CACHE.mkdir(parents=True, exist_ok=True)
    t.to_parquet(cache)
    return t[list(sites)]


def slot_temperature(t_hourly: pd.DataFrame, kw_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly ERA5 temperature (true UTC) on the meters' local half-hourly grid (linear in time);
    the returned frame carries ``kw_index`` so that ``day_slot_cube`` treats it like readings."""
    t = t_hourly.copy()
    t.index = utc_to_local(t.index)
    t = t[~t.index.duplicated(keep="first")]
    grid = local_clock(kw_index)
    t = t.reindex(t.index.union(grid)).interpolate("time", limit=3).reindex(grid)
    t.index = kw_index
    return t


# ------------------------------------------------------------------------------------------
# Calendar
# ------------------------------------------------------------------------------------------


def bank_holidays() -> pd.DatetimeIndex:
    from sense_energy.experiments.features import _holiday_set

    return pd.DatetimeIndex(sorted(pd.to_datetime(list(_holiday_set(range(2022, 2028))))))


def christmas_window(dates) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    md = d.month * 100 + d.day
    return np.asarray((md >= 1224) | (md <= 101))


# ------------------------------------------------------------------------------------------
# Inference helpers
# ------------------------------------------------------------------------------------------


def trust_bootstrap(values: pd.DataFrame, stat, trust_col="trust", draws=DRAWS, seed=SEED):
    """Percentile interval of ``stat(frame)`` over draws of whole trusts."""
    groups = values.groupby(trust_col).indices
    names = list(groups)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.choice(len(names), len(names))
        idx = np.concatenate([groups[names[i]] for i in pick])
        out.append(stat(values.iloc[idx]))
    out = np.asarray(out, dtype=float)
    return np.nanquantile(out, [0.025, 0.975], axis=0)


def dk_fit(data: pd.DataFrame, formula: str, date_col="date", panel=("site_code",), lag=14):
    """pyfixest OLS with Driscoll-Kraay standard errors (project rule: weather_causal.site_vcov).

    ``panel``: columns whose combination is one panel unit (one row for each date); Driscoll-
    Kraay sums the scores over all units of a date, so units of one site (half-hours) may
    correlate freely within a date and, through the 14-day kernel, across dates.
    """
    import pyfixest as pf

    from sense_energy.analysis.weather_causal import site_vcov

    data = data.copy()
    data["_panel"] = data.groupby(list(panel), sort=False).ngroup()
    vcov, kw = site_vcov(data, date_col=date_col, site_col="_panel", lag=lag)
    return pf.feols(formula, data=data, vcov=vcov, vcov_kwargs=kw)


def tidy(fit, keep=None) -> pd.DataFrame:
    t = (
        fit.tidy()
        .reset_index()
        .rename(
            columns={
                "Coefficient": "term",
                "Estimate": "estimate",
                "Std. Error": "se",
                "2.5%": "lo",
                "97.5%": "hi",
            }
        )
    )
    t = t[["term", "estimate", "se", "lo", "hi"]]
    t["lo"] = t.estimate - 1.96 * t.se
    t["hi"] = t.estimate + 1.96 * t.se
    if keep is not None:
        t = t[t.term.isin(keep)]
    return t.reset_index(drop=True)


def contrast(fit, weights: dict) -> dict:
    """Linear combination of coefficients with its Driscoll-Kraay interval."""
    names = list(fit.coef().index)
    w = np.zeros(len(names))
    for k, v in weights.items():
        w[names.index(k)] = v
    est = float(w @ fit.coef().to_numpy())
    se = float(np.sqrt(w @ fit._vcov @ w))
    return dict(estimate=est, se=se, lo=est - 1.96 * se, hi=est + 1.96 * se)


def timestamp_check() -> pd.DataFrame:
    """Share of meters with interpolated readings at stored 00:30-02:00 on spring-forward days."""
    import pyarrow.dataset as ds

    src = ds.dataset(INTERIM / "consumption_halfhourly.parquet")
    rows = []
    for day in clock_changes().query("kind == 'spring'").change_day:
        for hh in ("00:30", "01:00", "01:30", "02:00"):
            t = pd.Timestamp(f"{day.date()} {hh}", tz="UTC")
            tb = src.to_table(
                filter=(ds.field("energy_type") == "elec") & (ds.field("datetime") == t),
                columns=["site_code", "is_interpolated"],
            ).to_pandas()
            rows.append(
                dict(
                    day=day.date(),
                    stored=hh,
                    meters=len(tb),
                    interpolated_share=float(tb.is_interpolated.mean()),
                    sites=int(tb.site_code.nunique()),
                )
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# Daily panel (H3-H5)
# ------------------------------------------------------------------------------------------

WINDOWS = {
    "day_kw": (range(16, 36), 16),  # 08:00-18:00
    "core_kw": (range(18, 30), 10),  # 09:00-15:00 (daylight all year)
    "mid_kw": (range(20, 32), 10),  # 10:00-16:00
    "night_kw": (range(0, 10), 8),  # 00:00-05:00
    "floor_kw": (range(4, 8), 4),  # 02:00-04:00
    "all_kw": (range(0, 48), 44),
}


def daily_panel() -> pd.DataFrame:
    """One row for each site and local date: window means (kW), daily mean temperature."""
    cache = CACHE / "daily_panel.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    kw = load_kw()
    sites = site_table()
    sites = sites[sites.site_code.isin(kw.columns)].reset_index(drop=True)
    kw = kw[sites.site_code]
    cube, dates, cols = day_slot_cube(kw)
    nd, ns = len(dates), len(cols)
    out = {"date": np.repeat(dates, ns), "site_code": np.tile(cols, nd)}
    for name, (slots, need) in WINDOWS.items():
        part = cube[:, list(slots), :]
        m = np.nanmean(part, axis=1)
        m = np.where(np.isfinite(part).sum(axis=1) >= need, m, np.nan)
        out[name] = m.ravel()
    frame = pd.DataFrame(out)
    t = hourly_temperature(cols)
    t.index = utc_to_local(t.index)
    t = t[~t.index.duplicated(keep="first")]
    tmean = t.groupby(t.index.normalize()).mean().reindex(dates)
    frame["t_mean"] = tmean.to_numpy().ravel()
    frame["hdd"] = np.maximum(14 - frame.t_mean, 0)
    frame["cdd"] = np.maximum(frame.t_mean - 20, 0)
    hol = bank_holidays()
    frame["bank_holiday"] = frame.date.isin(hol)
    frame["dow"] = frame.date.dt.dayofweek
    frame["weekend"] = frame.dow >= 5
    meta = sites.set_index("site_code")
    for col in ("trust", "use", "is_chp", "supply_ok"):
        frame[col] = frame.site_code.map(meta[col])
    CACHE.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    return frame


if __name__ == "__main__":
    print("London 21 Dec sunrise and sunset, minutes UTC:", check_sun())
    chk = timestamp_check()
    OUT.mkdir(parents=True, exist_ok=True)
    chk.to_csv(OUT / "timestamp_check.csv", index=False)
    print(chk)
    print(clock_changes())
