"""Daily and monthly trust panels for the hospital-activity thread.

Electricity: site import of ``processed/elec/site/wide_raw.parquet`` with every half-hour masked
where a contributing meter's reading is estimated or interpolated (the forecast panel's rule,
``research_scope/meter_replay.original_readings``). A site-day needs 44 of 48 half-hours; its
import is the mean kW times 24. Sites flagged aggregate_supply, partial_supply or chp_mismatch
are left out. The stored meter stamps are local wall-clock times (not UTC; coordinator note of
2026-12-09, drivers/rhythm/common.py STORED_IS_LOCAL), so a day is 00:00-24:00 on the stored
clock; converting the stamps from UTC would run summer days from 23:00 to 23:00.

Usual level (import, weather and every activity measure alike): the mean of the same weekday
1, 2 and 3 weeks either side (six days), with bank holidays and 24 Dec to 1 Jan left out of
both the target days and the neighbours; at least four of the six neighbours must exist.

Trust-day import: the sum over the trust's sites with a reading and a usual level that day,
against the sum of their usual levels; a trust-day counts only if those sites carry at least
90% of the trust's median usual total (so a missing main site cannot change the mix).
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
OUT = ROOT / "results/experiments/drivers/activity"
CACHE = OUT / "cache"
SITE_FACTORS = ROOT / "results/experiments/hospital_forecast/main/site_factors"
TZ = "Europe/London"
BAD_SUPPLY = ("aggregate_supply", "partial_supply", "chp_mismatch")
SHIFTS = (-21, -14, -7, 7, 14, 21)
MIN_NEIGHBOURS = 4
MIN_SHARE = 0.9
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")

sys.path.insert(0, str(ROOT / "code/scripts/research_scope"))


# ------------------------------------------------------------------------------------------
# Sites and calendar
# ------------------------------------------------------------------------------------------


def sites() -> pd.DataFrame:
    """The 134 sites of the forecast study with the trust's ODS code."""
    s = pd.read_csv(SITE_FACTORS / "sites.csv")
    trusts = pd.read_parquet(INTERIM / "nhs_activity_trusts.parquet")
    code = trusts.assign(name=trusts.organisation_name.str.strip()).set_index("name").ods_code
    s["ods_code"] = s.trust.str.strip().map(code)
    assert s.ods_code.notna().all()
    s["use"] = s.use.fillna("other or unknown")
    s["keep"] = ~s.coverage_flag.isin(BAD_SUPPLY)
    return s


def excluded_days(dates) -> np.ndarray:
    """Bank holidays and 24 Dec to 1 Jan."""
    from sense_energy.experiments.features import _holiday_set

    d = pd.DatetimeIndex(dates)
    hol = pd.DatetimeIndex(sorted(pd.to_datetime(list(_holiday_set(range(2022, 2028))))))
    md = d.month * 100 + d.day
    return np.asarray(d.isin(hol) | (md >= 1224) | (md <= 101))


def usual(wide: pd.DataFrame) -> pd.DataFrame:
    """Mean of the same weekday 1-3 weeks either side (dates x units, complete daily index)."""
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    w = wide.reindex(full)
    w.loc[excluded_days(w.index)] = np.nan
    stack = np.stack([w.shift(-k).to_numpy(dtype=float) for k in SHIFTS])
    n = np.isfinite(stack).sum(axis=0)
    mean = np.nanmean(stack, axis=0)
    mean[n < MIN_NEIGHBOURS] = np.nan
    return pd.DataFrame(mean, index=full, columns=wide.columns).reindex(wide.index)


# ------------------------------------------------------------------------------------------
# Electricity and weather
# ------------------------------------------------------------------------------------------


def site_daily() -> pd.DataFrame:
    """Daily import (kWh) of each kept site, local dates x site codes."""
    cache = CACHE / "site_daily_kwh.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from meter_replay import original_readings

    raw = pd.read_parquet(DATA / "processed/elec/site/wide_raw.parquet")
    strict, _, _, _ = original_readings(DATA, raw)
    kw = pd.DataFrame(2.0 * strict, index=raw.index, columns=raw.columns).where(lambda x: x >= 0)
    stamps = kw.index.tz_localize(None) if kw.index.tz is not None else kw.index
    day = stamps.normalize()  # stored stamps are local wall-clock times
    n = kw.notna().groupby(day).sum()
    daily = (kw.groupby(day).mean() * 24).where(n >= 44)
    daily = daily[sites().query("keep").site_code]
    daily.index.name = "date"
    CACHE.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(cache)
    return daily


def site_weather() -> dict[str, pd.DataFrame]:
    from sense_energy.analysis.weather_causal import dose

    wx = pd.read_parquet(
        INTERIM / "weather_daily.parquet", columns=["site_code", "date", "t_mean", "solar_kwh_m2"]
    )
    t = wx.pivot(index="date", columns="site_code", values="t_mean")
    hdd, cdd = dose(t.to_numpy())
    return {
        "t_mean": t,
        "hdd": pd.DataFrame(hdd, index=t.index, columns=t.columns),
        "cdd": pd.DataFrame(cdd, index=t.index, columns=t.columns),
        "solar": wx.pivot(index="date", columns="site_code", values="solar_kwh_m2"),
    }


def trust_days(site_filter=None) -> pd.DataFrame:
    """Trust-day import against usual, with weather deviations (all dates of the record).

    ``site_filter``: optional function of the site table returning a boolean mask (e.g. acute
    inpatient sites only)."""
    s = sites().query("keep")
    if site_filter is not None:
        s = s[site_filter(s)]
    y = site_daily()[s.site_code]
    full = pd.date_range(y.index.min(), y.index.max(), freq="D")
    y = y.reindex(full)
    u = usual(y)
    ok = y.notna() & u.notna() & ~excluded_days(full)[:, None]
    wx = {k: v.reindex(full)[s.site_code] for k, v in site_weather().items()}
    wx_usual = {k: usual(v) for k, v in wx.items()}
    rows = []
    for ods, grp in s.groupby("ods_code"):
        cols = grp.site_code.tolist()
        yy = y[cols].where(ok[cols]).sum(axis=1, min_count=1)
        uu = u[cols].where(ok[cols]).sum(axis=1, min_count=1)
        typical = u[cols].sum(axis=1, min_count=len(cols)).median()
        if not np.isfinite(typical):
            typical = u[cols].sum(axis=1).median()
        frame = pd.DataFrame(
            {
                "date": full,
                "ods_code": ods,
                "y": yy.to_numpy(),
                "usual": uu.to_numpy(),
                "share": (uu / typical).to_numpy(),
                "n_sites": ok[cols].sum(axis=1).to_numpy(),
            }
        )
        for k in wx:
            frame[k] = wx[k][cols].mean(axis=1).to_numpy()
            frame[f"d_{k}"] = (wx[k][cols] - wx_usual[k][cols]).mean(axis=1).to_numpy()
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    out = out[out.share >= MIN_SHARE].copy()
    out["dev_y"] = 100 * (out.y / out.usual - 1)
    return out.reset_index(drop=True)


# ------------------------------------------------------------------------------------------
# Activity measures
# ------------------------------------------------------------------------------------------

WINTER = {
    "occ": "ga:total_g_a_beds_occ_d",
    "open": "ga:total_g_a_beds_open",
    "core": "ga_coreesc:total_core_beds_open",
    "esc": "ga_coreesc:total_escalation_beds_open",
    "cc_occ": "adult_cc:cc_adult_occ",
    "flu": "flu:g_a_flu_beds",
    "flu_cc": "flu:cc_flu_beds",
    "dv_adult": "adult_dv:adult_d_v_beds_closed",
    "dv_paed": "paed_dv:paeds_d_v_beds_closed",
    "long21": "longstay:21_days",
}


def winter_activity(codes) -> pd.DataFrame:
    """Daily winter sitrep measures of the given trusts with their usual levels."""
    u = pd.read_parquet(INTERIM / "uec_sitrep_daily.parquet")
    u = u[u.ods_code.isin(codes) & u.measure.isin(WINTER.values())]
    name = {v: k for k, v in WINTER.items()}
    wide = u.assign(m=u.measure.map(name)).pivot_table(
        index=["date", "ods_code"], columns="m", values="value", aggfunc="first"
    )
    wide["dv"] = wide[["dv_adult", "dv_paed"]].sum(axis=1, min_count=1)
    wide = wide.reset_index()
    wide["winter"] = np.where(wide.date.dt.month >= 7, wide.date.dt.year, wide.date.dt.year - 1)
    out = []
    for _, g in wide.groupby("winter"):
        for m in ["occ", "open", "core", "esc", "cc_occ", "flu", "dv", "long21"]:
            if m not in g or g[m].isna().all():
                g[f"u_{m}"] = np.nan
                continue
            p = g.pivot(index="date", columns="ods_code", values=m)
            p = p.reindex(pd.date_range(p.index.min(), p.index.max(), freq="D"))
            uu = usual(p).stack(future_stack=True).rename(f"u_{m}")
            g = g.merge(uu.rename_axis(["date", "ods_code"]).reset_index(), how="left")
        out.append(g)
    return pd.concat(out, ignore_index=True)


def covid_activity(codes) -> pd.DataFrame:
    c = pd.read_parquet(INTERIM / "ukhsa_covid_trust_daily.parquet")
    c = c[c.ods_code.isin(codes)]
    out = c[["date", "ods_code"]].copy()
    for m in ["covid_beds", "covid_admissions"]:
        p = c.pivot(index="date", columns="ods_code", values=m)
        p = p.reindex(pd.date_range(p.index.min(), p.index.max(), freq="D"))
        uu = usual(p).stack(future_stack=True).rename(f"u_{m}")
        out = out.merge(c[["date", "ods_code", m]], how="left").merge(
            uu.rename_axis(["date", "ods_code"]).reset_index(), how="left"
        )
    return out


def monthly_beds(codes) -> pd.DataFrame:
    b = pd.read_parquet(INTERIM / "beds_sitrep_monthly.parquet")
    b = b[b.ods_code.isin(codes)]
    keep = {
        "g_a_beds_available": "ga_avail",
        "g_a_beds_occupied": "ga_occ",
        "g_a_escalation_beds_available": "ga_esc",
        "adult_critical_care_beds_occupied": "cc_occ_m",
    }
    b = b[b.measure.isin(keep)].assign(m=lambda x: x.measure.map(keep))
    return b.pivot_table(index=["ods_code", "month"], columns="m", values="value").reset_index()


def site_monthly(min_day_share=0.8) -> pd.DataFrame:
    """Site-month mean daily import (kWh) with weather means; months with 80% of days."""
    y = site_daily()
    month = y.index.to_period("M").to_timestamp()
    n = y.notna().groupby(month).sum()
    days = pd.Series(y.index.days_in_month, index=y.index).groupby(month).first()
    mean = y.groupby(month).mean().where(n.div(days, axis=0) >= min_day_share)
    wx = site_weather()
    out = mean.stack().rename("kwh").rename_axis(["month", "site_code"]).reset_index()
    for k in ("hdd", "cdd"):
        m = wx[k].groupby(wx[k].index.to_period("M").to_timestamp()).mean()
        out = out.merge(
            m.stack().rename(k).rename_axis(["month", "site_code"]).reset_index(), how="left"
        )
    return out


def trust_months(site_filter=None, min_month_share=0.9) -> pd.DataFrame:
    """Trust-month mean daily import over the trust's steady sites (a site counts if it has a
    valid month in 90% of the months; a trust-month counts if all its steady sites are valid)."""
    s = sites().query("keep")
    if site_filter is not None:
        s = s[site_filter(s)]
    sm = site_monthly()
    sm = sm[sm.site_code.isin(s.site_code)].merge(s[["site_code", "ods_code"]])
    months = sm.month.nunique()
    share = sm.groupby("site_code").month.nunique() / months
    steady = share[share >= min_month_share].index
    sm = sm[sm.site_code.isin(steady)]
    need = sm.groupby("ods_code").site_code.nunique()
    tm = sm.groupby(["ods_code", "month"]).agg(
        kwh=("kwh", "sum"), hdd=("hdd", "mean"), cdd=("cdd", "mean"), n=("site_code", "nunique")
    )
    tm = tm.reset_index()
    tm = tm[tm.n.eq(tm.ods_code.map(need))]
    return tm.drop(columns="n")
