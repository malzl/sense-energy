"""Weather resolution and humidity: does the 5.5 km CERRA reanalysis explain site import better
than the 31 km ERA5 the project uses? Four hypotheses, stated before the tests.

H1  Better fit. Daily site import is fitted better out of sample with CERRA temperature than
    with ERA5 temperature. Per site: OLS of daily mean import (kW) on heating degree-days
    (base 15.5 C), cooling degree-days (base 18 C), weekday, bank-holiday and Christmas-period
    terms; fit December 2022 to May 2025, test June 2025 to the end of the record (May 2026).
    Outcome: the change in each site's test RMSE, CERRA against ERA5, in % of ERA5's RMSE,
    averaged over sites. Shown for all sites, by urban class, and on hot (daily mean 18 C or
    more) and cold (5 C or less) test days, the class taken from the mean of the two sources
    so neither source picks its own days. 95% intervals: 3,999 draws of whole trusts; second
    interval: 3,999 draws of whole test weeks. Second confirmation: (a) ERA5 sampled at the
    same eight three-hourly times (like for like), (b) RMSE after removing each site's mean
    test-year shift, (c) ERA5-Land (9 km) and the nearest station as further thermometers.
H2  Urban heat. The CERRA-minus-ERA5 temperature offset at sites rises with population
    density, more at night (00 and 03 UTC) than by day (12 and 15 UTC) and more on hot days.
    Slope of the site's mean offset per doubling of density (log2), whole-trust bootstrap.
    Second confirmation: the night-minus-day offset (cancels a fixed height difference), the
    offset with the grid-point height gap taken out (6.5 C per km; grid_heights.py), and
    placebos with ERA5-Land minus ERA5 (no town surface) and the stations (mostly outside towns).
H3  Hot-day classification. Count the scored test site-days that change hot/not-hot or
    cold/not-cold class between ERA5 and CERRA daily means; compare the extra error of
    Chronos-3 Large (hot-day minus mild-day mean percent error, as on the site factors slide)
    under each class set. Whole-trust bootstrap of the difference.
H4  Humidity. On hot days, import above each site's temperature fit rises with dew point at
    sites with a high share of cooled or ventilated floor and not at others. Panel of hot
    site-days (ERA5 daily mean 18 C or more) at sites without on-site generation; outcome is
    the residual in % of the fit; regressors dew point and dew point x cooled-or-ventilated
    share, with daily mean and maximum temperature (and squares) and daily sunshine held fixed
    and site x calendar-month effects. Driscoll-Kraay standard errors (weather_causal.site_vcov).
    Second confirmation:
    CERRA dew point (from relative humidity), a mild-day placebo (12 to 18 C) and a split by
    year.

Run (CPU, one thread, low priority):
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nice -n 19 .venv/bin/python code/scripts/drivers/weather/resolution_tests.py

Reads interim/{weather_reanalysis, weather_daily, weather_land, weather_daily_isd, cerra_sites,
site_context}.parquet, processed/elec/site/wide_raw.parquet, the site factors files. Writes
results/experiments/drivers/weather/*.csv and summary.json.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sense_energy.analysis import weather_causal as wc  # noqa: E402
from sense_energy.config import INTERIM_DIR, PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from sense_energy.experiments.features import _holiday_set  # noqa: E402

TZ = "Europe/London"
OUT = PROJECT_ROOT / "results/experiments/drivers/weather"
FACTORS = PROJECT_ROOT / "results/experiments/hospital_forecast/main/site_factors"
TRAIN_END = pd.Timestamp("2025-05-31")
TEST_START = pd.Timestamp("2025-06-01")
HDD_BASE, CDD_BASE = 15.5, 18.0
HOT, COLD = 18.0, 5.0
MIN_PERIODS = 44
#: Meter stamps are local wall-clock time with a UTC label (interpolated readings fill the
#: missing spring-forward hour; site profiles do not move at clock changes): read them as
#: local without converting (as code/scripts/drivers/rhythm/common.py). Reanalysis stamps are
#: true UTC and are converted to Europe/London days.
STORED_IS_LOCAL = True
DRAWS = 3999
SEED = 20261209
NIGHT_UTC, DAY_UTC = (0, 3), (12, 15)
SOURCES = ["ERA5", "ERA5 3-hourly", "ERA5-Land", "CERRA", "station"]


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------


def london_date(dt: pd.Series) -> pd.Series:
    return dt.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()


def dew_point(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Magnus formula over water (Alduchov and Eskridge 1996), degC."""
    b, c = 17.625, 243.04
    g = np.log(np.clip(rh, 1e-3, 100) / 100) + b * t_c / (c + t_c)
    return c * g / (b - g)


def three_hourly_daily(h: pd.DataFrame, name: str) -> pd.DataFrame:
    """Daily mean, night and day means and mean dew point of the eight 3-hourly UTC times
    (00, 03 ... 21) inside each Europe/London day; whole days only."""
    h = h[h.datetime.dt.hour % 3 == 0].copy()
    h["date"] = london_date(h.datetime)
    hr = h.datetime.dt.hour
    h["t_night"] = h.t2m.where(hr.isin(NIGHT_UTC))
    h["t_day"] = h.t2m.where(hr.isin(DAY_UTC))
    g = h.groupby(["site_code", "date"])
    out = g.agg(
        t_mean=("t2m", "mean"),
        t_max=("t2m", "max"),
        t_night=("t_night", "mean"),
        t_day=("t_day", "mean"),
        td_mean=("td", "mean"),
        n=("t2m", "count"),
    ).reset_index()
    out = out[out.n == 8].drop(columns="n")
    return out.assign(source=name)


def era5_tables() -> dict[str, pd.DataFrame]:
    h = pd.read_parquet(
        INTERIM_DIR / "weather_reanalysis.parquet", columns=["site_code", "datetime", "t2m", "d2m"]
    )
    h["datetime"] = pd.to_datetime(h.datetime, utc=True)
    h["t2m"] = h.t2m - 273.15
    h["td"] = h.d2m - 273.15
    era3 = three_hourly_daily(h, "ERA5 3-hourly")
    d = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet",
        columns=["site_code", "date", "t_mean", "t_max", "td_mean"],
    )
    d = d.merge(
        era3[["site_code", "date", "t_night", "t_day"]], on=["site_code", "date"], how="left"
    )
    land = pd.read_parquet(
        INTERIM_DIR / "weather_land.parquet", columns=["site_code", "datetime", "t2m", "d2m"]
    )
    land["datetime"] = pd.to_datetime(land.datetime, utc=True)
    land["t2m"] = land.t2m - 273.15
    land["td"] = land.d2m - 273.15
    st = pd.read_parquet(
        INTERIM_DIR / "weather_daily_isd.parquet", columns=["site_code", "date", "t_mean", "t_max"]
    )
    return {
        "ERA5": d.assign(source="ERA5"),
        "ERA5 3-hourly": era3,
        "ERA5-Land": three_hourly_daily(land, "ERA5-Land"),
        "station": st.assign(source="station"),
    }


def cerra_table() -> pd.DataFrame | None:
    path = INTERIM_DIR / "cerra_sites.parquet"
    if not path.exists():
        return None
    h = pd.read_parquet(path, columns=["site_code", "datetime", "t2m", "rh2m"])
    h["datetime"] = pd.to_datetime(h.datetime, utc=True)
    h["td"] = dew_point(h.t2m.to_numpy("float64"), h.rh2m.to_numpy("float64"))
    return three_hourly_daily(h, "CERRA")


def thermometers() -> pd.DataFrame:
    tabs = era5_tables()
    c = cerra_table()
    if c is not None:
        tabs["CERRA"] = c
    cols = ["site_code", "date", "source", "t_mean", "t_max", "t_night", "t_day", "td_mean"]
    out = pd.concat([t.reindex(columns=cols) for t in tabs.values()], ignore_index=True)
    out["date"] = pd.to_datetime(out.date)
    return out


def daily_import() -> pd.DataFrame:
    """Daily mean import (kW) for each site and Europe/London day with 44 or more readings."""
    w = pd.read_parquet(PROCESSED_DIR / "elec" / "site" / "wide_raw.parquet") * 2.0
    idx = pd.to_datetime(w.index, utc=True)
    local = idx.tz_localize(None) if STORED_IS_LOCAL else idx.tz_convert(TZ).tz_localize(None)
    day = local.normalize()
    ok = w.notna().groupby(day).sum() >= MIN_PERIODS
    mean = w.groupby(day).mean().where(ok)
    out = mean.stack().rename("kw").rename_axis(["date", "site_code"]).reset_index()
    out = out[out.kw > 0]
    hol = pd.DatetimeIndex(sorted(_holiday_set(range(2022, 2027))))
    md = out.date.dt.month * 100 + out.date.dt.day
    out["holiday"] = out.date.isin(hol).astype(float)
    out["christmas"] = ((md >= 1224) | (md <= 101)).astype(float)
    out["dow"] = out.date.dt.dayofweek
    return out


def site_info() -> pd.DataFrame:
    s = pd.read_csv(FACTORS / "sites.csv")[
        ["site_code", "trust", "latitude", "longitude", "chp", "no_chp", "main", "cooled_vent"]
    ]
    s["trust"] = s.trust.str.strip()
    ctx = pd.read_parquet(INTERIM_DIR / "site_context.parquet")[
        ["site_code", "urban", "ruc21", "density_km2"]
    ]
    return s.merge(ctx, on="site_code", how="left")


# ------------------------------------------------------------------------------------------
# H1: out-of-sample fit of daily import with each thermometer
# ------------------------------------------------------------------------------------------


def design(d: pd.DataFrame) -> np.ndarray:
    t = d.t_mean.to_numpy()
    cols = [
        np.ones(len(d)),
        np.maximum(HDD_BASE - t, 0),
        np.maximum(t - CDD_BASE, 0),
        d.holiday.to_numpy(),
        d.christmas.to_numpy(),
    ]
    cols += [(d.dow.to_numpy() == k).astype(float) for k in range(1, 7)]
    return np.column_stack(cols)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cdd_base: float = CDD_BASE):
    global CDD_BASE
    keep, CDD_BASE = CDD_BASE, cdd_base
    try:
        xtr, xte = design(train), design(test)
    finally:
        CDD_BASE = keep
    beta, *_ = np.linalg.lstsq(xtr, train.kw.to_numpy(), rcond=None)
    return xte @ beta, xtr @ beta


def h1_predictions(y: pd.DataFrame, th: pd.DataFrame, sources: list[str], cdd_base=CDD_BASE):
    """Per site and source: test-period predictions on the site-days every source covers."""
    wide = th[th.source.isin(sources)].pivot_table(
        index=["site_code", "date"], columns="source", values="t_mean"
    )
    wide = wide.dropna().reset_index()
    panel = y.merge(wide, on=["site_code", "date"], how="inner")
    rows = []
    for _site, g in panel.groupby("site_code"):
        tr = g[g.date <= TRAIN_END]
        te = g[g.date >= TEST_START]
        if len(tr) < 365 or len(te) < 180:
            continue
        out = te[["site_code", "date", "kw"]].copy()
        out["t_ref"] = te[sources].mean(axis=1).to_numpy()
        for s in sources:
            pred, _ = fit_predict(
                tr.assign(t_mean=tr[s]), te.assign(t_mean=te[s]), cdd_base=cdd_base
            )
            out[f"pred|{s}"] = pred
            out[f"t|{s}"] = te[s].to_numpy()
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def week_blocks(dates: pd.Series) -> np.ndarray:
    return ((dates - TEST_START).dt.days // 7).to_numpy()


def paired_rmse(pred: pd.DataFrame, a: str, b: str, mask=None, demean=False, sites=None):
    """Mean over sites of 100 * (RMSE_b / RMSE_a - 1), with whole-trust and whole-week
    bootstrap intervals. ``demean`` removes each site's mean test-period error first."""
    p = pred if mask is None else pred[mask]
    p = p.copy()
    ea = p.kw - p[f"pred|{a}"]
    eb = p.kw - p[f"pred|{b}"]
    if demean:
        ea = ea - ea.groupby(p.site_code).transform("mean")
        eb = eb - eb.groupby(p.site_code).transform("mean")
    p["sa"], p["sb"] = ea**2, eb**2
    p["wk"] = week_blocks(p.date)
    # per site x week sums
    g = p.groupby(["site_code", "wk"]).agg(sa=("sa", "sum"), sb=("sb", "sum"), n=("sa", "size"))
    sa = g.sa.unstack(fill_value=0.0)
    sb = g.sb.unstack(fill_value=0.0)
    n = g.n.unstack(fill_value=0)
    ok = n.sum(axis=1) >= 3
    sa, sb, n = sa[ok], sb[ok], n[ok]
    site_codes = sa.index.to_numpy()
    ratio = np.sqrt(sb.sum(axis=1) / sa.sum(axis=1)).to_numpy()
    d = 100 * (ratio - 1)
    est = float(np.mean(d))
    trusts = sites.set_index("site_code").trust.reindex(site_codes).fillna("unknown").to_numpy()
    rng = np.random.default_rng(SEED)
    codes, grp = np.unique(trusts, return_inverse=True)
    members = [np.flatnonzero(grp == k) for k in range(len(codes))]
    tb = np.empty(DRAWS)
    for i in range(DRAWS):
        pick = rng.integers(0, len(codes), len(codes))
        idx = np.concatenate([members[k] for k in pick])
        tb[i] = d[idx].mean()
    # whole-week bootstrap: resample test weeks, same weeks for every site
    A, B, W = sa.to_numpy(), sb.to_numpy(), sa.shape[1]
    wb = np.empty(DRAWS)
    for i in range(DRAWS):
        cnt = np.bincount(rng.integers(0, W, W), minlength=W)
        ra, rb = A @ cnt, B @ cnt
        good = ra > 0
        wb[i] = 100 * np.mean(np.sqrt(rb[good] / ra[good]) - 1)
    better = float(np.mean(d < 0))
    return dict(
        a=a,
        b=b,
        sites=int(len(d)),
        trusts=int(len(codes)),
        site_days=int(n.to_numpy().sum()),
        change_pct=est,
        median_pct=float(np.median(d)),
        trust_lo=float(np.quantile(tb, 0.025)),
        trust_hi=float(np.quantile(tb, 0.975)),
        week_lo=float(np.quantile(wb, 0.025)),
        week_hi=float(np.quantile(wb, 0.975)),
        share_sites_better=better,
        rmse_a_kw_median=float(np.median(np.sqrt(sa.sum(axis=1) / n.sum(axis=1)))),
    ), pd.DataFrame({"site_code": site_codes, "change_pct": d})


def h1(y, th, sites):
    have = set(th.source.unique())
    rows, per_site = [], []
    if "CERRA" not in have:
        return pd.DataFrame(), pd.DataFrame(), {}
    # primary: ERA5 (project, 24 hours) against CERRA; ERA5 3-hourly as like-for-like
    srcs = ["ERA5", "ERA5 3-hourly", "ERA5-Land", "CERRA"]
    pred = h1_predictions(y, th, srcs)
    pred = pred.merge(sites[["site_code", "urban"]], on="site_code", how="left")
    hot = pred.t_ref >= HOT
    cold = pred.t_ref <= COLD
    subsets = {
        "all days": None,
        "hot days": hot,
        "cold days": cold,
        "major conurbation": pred.urban.eq("major conurbation"),
        "city and town": pred.urban.eq("city and town"),
        "rural": pred.urban.eq("rural"),
    }
    comparisons = [
        ("ERA5", "CERRA", "primary"),
        ("ERA5 3-hourly", "CERRA", "like for like"),
        ("ERA5", "ERA5-Land", "ERA5-Land"),
        ("ERA5", "ERA5 3-hourly", "sampling"),
    ]
    for a, b, role in comparisons:
        for name, m in subsets.items():
            for demean in (False, True):
                r, ps = paired_rmse(pred, a, b, mask=m, demean=demean, sites=sites)
                rows.append(dict(role=role, subset=name, demeaned=demean, **r))
                if role == "primary" and not demean:
                    per_site.append(ps.assign(subset=name))
    # alternative cooling base 15.5 C
    pred2 = h1_predictions(y, th, ["ERA5", "CERRA"], cdd_base=HDD_BASE)
    for name, m in (
        ("all days", None),
        ("hot days", pred2.t_ref >= HOT),
        ("cold days", pred2.t_ref <= COLD),
    ):
        r, _ = paired_rmse(pred2, "ERA5", "CERRA", mask=m, sites=sites)
        rows.append(dict(role="cooling base 15.5", subset=name, demeaned=False, **r))
    counts = {
        "test_site_days": int(len(pred)),
        "hot_site_days": int(hot.sum()),
        "cold_site_days": int(cold.sum()),
        "sites": int(pred.site_code.nunique()),
    }
    return pd.DataFrame(rows), pd.concat(per_site, ignore_index=True), counts


# ------------------------------------------------------------------------------------------
# H2: CERRA minus ERA5 offset against urban density
# ------------------------------------------------------------------------------------------


def slope_boot(d: pd.DataFrame, outcome: str, factor: str, rng) -> dict:
    d = d.dropna(subset=[outcome, factor]).reset_index(drop=True)
    x = np.column_stack([np.ones(len(d)), d[factor].to_numpy()])
    yv = d[outcome].to_numpy()
    est = np.linalg.lstsq(x, yv, rcond=None)[0][1]
    groups = d.groupby("trust").indices
    names = list(groups)
    boots = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(names), len(names))
        idx = np.concatenate([groups[names[k]] for k in pick])
        if np.ptp(x[idx, 1]) == 0:
            continue
        boots.append(np.linalg.lstsq(x[idx], yv[idx], rcond=None)[0][1])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(
        outcome=outcome, factor=factor, n=len(d), trusts=len(names), slope=est, lo=lo, hi=hi
    )


def h2(th: pd.DataFrame, sites: pd.DataFrame, panel_sites: list[str]):
    wide = {
        v: th.pivot_table(index=["site_code", "date"], columns="source", values=v)
        for v in ("t_mean", "t_night", "t_day")
    }
    rows = []
    rng = np.random.default_rng(SEED)
    site_rows = []
    pairs = [("CERRA", "ERA5 3-hourly"), ("ERA5-Land", "ERA5 3-hourly"), ("station", "ERA5")]
    for b, a in pairs:
        if b not in wide["t_mean"] or a not in wide["t_mean"]:
            continue
        t = wide["t_mean"][[a, b]].dropna()
        off = (t[b] - t[a]).rename("all")
        frames = [off]
        hot = t.mean(axis=1) >= HOT
        frames.append(off[hot].rename("hot"))
        frames.append(off[~hot].rename("not hot"))
        if b != "station":
            for part in ("t_night", "t_day"):
                w = wide[part][[a, b]].dropna()
                frames.append((w[b] - w[a]).rename(part.split("_")[1]))
                wh = w[w.index.isin(t.index[hot])]
                frames.append((wh[b] - wh[a]).rename(part.split("_")[1] + " hot"))
        per = pd.concat([f.groupby(level="site_code").mean() for f in frames], axis=1).reset_index()
        if "night" in per:
            per["night minus day"] = per["night"] - per["day"]
        if "night hot" in per:
            per["night minus day hot"] = per["night hot"] - per["day hot"]
        per = per.merge(sites, on="site_code", how="inner")
        per["log2_density"] = np.log2(per.density_km2)
        per["pair"] = f"{b} minus {a}"
        if b == "CERRA" and HEIGHTS.exists():
            # height-adjusted: add back the standard lapse over the grid-point height gap
            h = pd.read_parquet(HEIGHTS).set_index("site_code")
            gap_m = per.site_code.map(h.cerra_height_m - h.era5_height_m)
            per["height_gap_m"] = gap_m
            for col in ("all", "night", "day", "night hot"):
                per[col + " height-adjusted"] = per[col] + LAPSE_C_PER_M * gap_m
        site_rows.append(per)
        for scope, d in (("all 134 sites", per), ("panel", per[per.site_code.isin(panel_sites)])):
            for outcome in [c for c in per.columns if c in OFFSET_COLUMNS]:
                r = slope_boot(d, outcome, "log2_density", rng)
                rows.append(dict(pair=f"{b} minus {a}", scope=scope, **r))
    by_class = []
    for per in site_rows:
        for col in [c for c in per.columns if c in OFFSET_COLUMNS]:
            g = per.groupby("urban")[col].agg(["mean", "count"]).reset_index()
            by_class.append(g.assign(pair=per.pair.iloc[0], offset=col))
    return (
        pd.DataFrame(rows),
        pd.concat(site_rows, ignore_index=True),
        pd.concat(by_class, ignore_index=True),
    )


HEIGHTS = INTERIM_DIR.parent / "external" / "weather" / "cerra" / "site_heights.parquet"
LAPSE_C_PER_M = 0.0065
OFFSET_COLUMNS = [
    "all height-adjusted",
    "night height-adjusted",
    "day height-adjusted",
    "night hot height-adjusted",
    "height_gap_m",
    "all",
    "hot",
    "not hot",
    "night",
    "day",
    "night hot",
    "day hot",
    "night minus day",
    "night minus day hot",
]


# ------------------------------------------------------------------------------------------
# H3: hot-day and cold-day classes of the scored test site-days
# ------------------------------------------------------------------------------------------


def extra_error(days: pd.DataFrame, temp: str) -> pd.DataFrame:
    cls = np.select([days[temp] >= HOT, days[temp] <= COLD], ["hot", "cold"], "mild")
    d = days.assign(cls=cls)
    rows = []
    for site, g in d.groupby("site"):
        mild = g[g.cls.eq("mild")]
        row = dict(site=site, trust=g.trust.iloc[0])
        for k in ("hot", "cold"):
            part = g[g.cls.eq(k)]
            row[f"{k}_days"] = len(part)
            row[f"{k}_extra"] = (
                part.e_Large.mean() - mild.e_Large.mean()
                if len(part) >= 3 and len(mild) >= 10
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def h3(th: pd.DataFrame):
    days = pd.read_parquet(FACTORS / "site_days.parquet")
    days["trust"] = days.trust.str.strip()
    wide = th.pivot_table(index=["site_code", "date"], columns="source", values="t_mean")
    wide = wide.reset_index().rename(columns={"site_code": "site", "date": "day"})
    keep = ["site", "day"] + [
        c for c in ("ERA5", "CERRA", "ERA5-Land", "ERA5 3-hourly") if c in wide
    ]
    days = days.merge(wide[keep], on=["site", "day"], how="left")
    if "CERRA" not in days:
        return {}, pd.DataFrame()
    days = days.dropna(subset=["ERA5", "CERRA"]).reset_index(drop=True)
    out = {"site_days": int(len(days)), "sites": int(days.site.nunique())}
    out["dates"] = int(days.day.nunique())
    for k, f in (("hot", lambda t: t >= HOT), ("cold", lambda t: t <= COLD)):
        e, c, i = f(days.ERA5), f(days.CERRA), f(days.temp)
        out[f"{k}_era5"] = int(e.sum())
        out[f"{k}_cerra"] = int(c.sum())
        out[f"{k}_issued"] = int(i.sum())
        out[f"{k}_era5_only"] = int((e & ~c).sum())
        out[f"{k}_cerra_only"] = int((c & ~e).sum())
        out[f"{k}_changed"] = int((e != c).sum())
        out[f"{k}_changed_pct"] = float(100 * (e != c).mean())
        e3 = f(days["ERA5 3-hourly"])
        out[f"{k}_changed_sampling_only"] = int((e != e3).sum())
        out[f"{k}_changed_like_for_like"] = int((e3 != c).sum())
    out["any_class_changed"] = int(
        (
            np.select([days.ERA5 >= HOT, days.ERA5 <= COLD], [1, -1], 0)
            != np.select([days.CERRA >= HOT, days.CERRA <= COLD], [1, -1], 0)
        ).sum()
    )
    # extra error under each class set; paired difference with a whole-trust bootstrap
    ex = {s: extra_error(days, col) for s, col in (("ERA5", "ERA5"), ("CERRA", "CERRA"))}
    ex["issued"] = extra_error(days, "temp")
    rng = np.random.default_rng(SEED)
    table = []
    for k in ("hot", "cold"):
        m = ex["ERA5"][["site", "trust", f"{k}_extra"]].merge(
            ex["CERRA"][["site", f"{k}_extra"]], on="site", suffixes=("_e", "_c")
        )
        m = m.dropna().reset_index(drop=True)
        groups = m.groupby("trust").indices
        names = list(groups)
        boots = {"e": [], "c": [], "d": []}
        for _ in range(DRAWS):
            pick = rng.integers(0, len(names), len(names))
            idx = np.concatenate([groups[names[j]] for j in pick])
            e = m[f"{k}_extra_e"].to_numpy()[idx].mean()
            c = m[f"{k}_extra_c"].to_numpy()[idx].mean()
            boots["e"].append(e)
            boots["c"].append(c)
            boots["d"].append(c - e)
        for s, col in (("ERA5", "e"), ("CERRA", "c"), ("CERRA minus ERA5", "d")):
            est = (
                m[f"{k}_extra_{col}"].mean()
                if col != "d"
                else (m[f"{k}_extra_c"] - m[f"{k}_extra_e"]).mean()
            )
            lo, hi = np.quantile(boots[col], [0.025, 0.975])
            table.append(
                dict(cls=k, classes=s, sites=len(m), trusts=len(names), extra=est, lo=lo, hi=hi)
            )
        iss = ex["issued"][f"{k}_extra"].dropna()
        table.append(
            dict(cls=k, classes="issued forecast", sites=len(iss), trusts=np.nan, extra=iss.mean())
        )
    table += h3_pooled(days, rng)
    return out, pd.DataFrame(table)


def h3_pooled(days: pd.DataFrame, rng) -> list[dict]:
    """Second check: site-day regression of the Chronos-3 Large percent error on hot and cold
    indicators with site effects (site means removed), under each class set; whole-trust
    bootstrap of the CERRA-minus-ERA5 difference in each coefficient."""
    d = days.dropna(subset=["e_Large"]).reset_index(drop=True)
    y = d.e_Large - d.groupby("site").e_Large.transform("mean")

    def coefs(idx):
        out = {}
        for src in ("ERA5", "CERRA"):
            x = np.column_stack([(d[src].to_numpy() >= HOT), (d[src].to_numpy() <= COLD)]).astype(
                float
            )[idx]
            x = x - pd.DataFrame(x).groupby(d.site.to_numpy()[idx]).transform("mean").to_numpy()
            out[src] = np.linalg.lstsq(x, y.to_numpy()[idx], rcond=None)[0]
        return out

    every = np.arange(len(d))
    est = coefs(every)
    groups = d.groupby("trust").indices
    names = list(groups)
    boots = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(names), len(names))
        b = coefs(np.concatenate([groups[names[k]] for k in pick]))
        boots.append(np.concatenate([b["ERA5"], b["CERRA"], b["CERRA"] - b["ERA5"]]))
    boots = np.array(boots)
    point = np.concatenate([est["ERA5"], est["CERRA"], est["CERRA"] - est["ERA5"]])
    rows = []
    labels = [
        (c, k)
        for c in ("pooled ERA5", "pooled CERRA", "pooled CERRA minus ERA5")
        for k in ("hot", "cold")
    ]
    for j, (classes, cls) in enumerate(labels):
        lo, hi = np.quantile(boots[:, j], [0.025, 0.975])
        rows.append(
            dict(
                cls=cls,
                classes=classes,
                sites=int(d.site.nunique()),
                trusts=len(names),
                extra=float(point[j]),
                lo=float(lo),
                hi=float(hi),
            )
        )
    return rows


# ------------------------------------------------------------------------------------------
# H4: humidity on hot days
# ------------------------------------------------------------------------------------------


def residual_panel(y: pd.DataFrame, th: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Each site-day's import above its whole-record temperature fit (ERA5), in % of the fit,
    with ERA5 and CERRA dew points and temperatures."""
    e = th[th.source.eq("ERA5")][["site_code", "date", "t_mean", "t_max", "td_mean"]]
    sun = pd.read_parquet(
        INTERIM_DIR / "weather_daily.parquet", columns=["site_code", "date", "solar_kwh_m2"]
    )
    panel = y.merge(e, on=["site_code", "date"], how="inner").merge(
        sun, on=["site_code", "date"], how="left"
    )
    c = th[th.source.eq("CERRA")][["site_code", "date", "t_mean", "t_max", "td_mean"]]
    if len(c):
        panel = panel.merge(
            c.rename(columns={"t_mean": "t_mean_c", "t_max": "t_max_c", "td_mean": "td_c"}),
            on=["site_code", "date"],
            how="left",
        )
    parts = []
    for _, g in panel.groupby("site_code"):
        if len(g) < 365:
            continue
        _, fitted = fit_predict(g, g)
        g = g.assign(fit=fitted)
        if "t_mean_c" in g:  # the same fit with CERRA temperature, for the CERRA check
            gc = g.dropna(subset=["t_mean_c"])
            if len(gc) >= 365:
                _, fc = fit_predict(gc.assign(t_mean=gc.t_mean_c), gc.assign(t_mean=gc.t_mean_c))
                g.loc[gc.index, "fit_c"] = fc
        parts.append(g)
    p = pd.concat(parts, ignore_index=True)
    p = p[p.fit > 0]
    p["resid_pct"] = 100 * (p.kw - p.fit) / p.fit
    if "fit_c" in p:
        p["resid_pct_c"] = 100 * (p.kw - p.fit_c) / p.fit_c.where(p.fit_c > 0)
    p = p.merge(sites[["site_code", "trust", "no_chp", "cooled_vent"]], on="site_code")
    p["year"] = p.date.dt.year
    p["site_month"] = p.site_code + "|" + p.date.dt.strftime("%Y-%m")
    return p


def h4_fit(
    d: pd.DataFrame, td: str, t: str, tmax: str, label: str, outcome: str = "resid_pct"
) -> list[dict]:
    import pyfixest as pf

    d = d.dropna(subset=[outcome, td, t, tmax, "cooled_vent", "solar_kwh_m2"]).copy()
    d["resid_pct"] = d[outcome]
    d["td"] = d[td]
    d["td_x_cv"] = d[td] * d.cooled_vent
    d["t1"], d["t2"] = d[t], d[t] ** 2
    d["x1"], d["x2"] = d[tmax], d[tmax] ** 2
    vcov, kw = wc.site_vcov(d)
    fit = pf.feols(
        "resid_pct ~ td + td_x_cv + t1 + t2 + x1 + x2 + solar_kwh_m2 | site_month",
        data=d,
        vcov=vcov,
        vcov_kwargs=kw,
    )
    tidy = fit.tidy()
    rows = []
    b = fit.coef()
    v = fit._vcov
    names = list(b.index)
    i, j = names.index("td"), names.index("td_x_cv")
    for term, est, se in (
        ("dew point at no cooled floor", b["td"], tidy.loc["td", "Std. Error"]),
        ("extra per unit cooled share", b["td_x_cv"], tidy.loc["td_x_cv", "Std. Error"]),
        (
            "dew point at all floor cooled",
            b["td"] + b["td_x_cv"],
            np.sqrt(v[i, i] + v[j, j] + 2 * v[i, j]),
        ),
    ):
        rows.append(
            dict(
                spec=label,
                term=term,
                estimate=float(est),
                se=float(se),
                lo=float(est - 1.96 * se),
                hi=float(est + 1.96 * se),
                site_days=int(len(d)),
                sites=int(d.site_code.nunique()),
                dates=int(d.date.nunique()),
            )
        )
    return rows


def h4(p: pd.DataFrame) -> pd.DataFrame:
    base = p[p.no_chp.astype(bool)]
    hot = base.t_mean >= HOT
    mild = (base.t_mean >= 12) & (base.t_mean < HOT)
    rows = []
    rows += h4_fit(base[hot], "td_mean", "t_mean", "t_max", "primary: ERA5 dew point, hot days")
    if "td_c" in base:
        hot_c = base.t_mean_c >= HOT
        rows += h4_fit(
            base[hot_c],
            "td_c",
            "t_mean_c",
            "t_max_c",
            "CERRA dew point, CERRA hot days",
            outcome="resid_pct_c",
        )
    rows += h4_fit(base[mild], "td_mean", "t_mean", "t_max", "placebo: mild days 12 to 18 C")
    for yrs, name in (((2023, 2024), "2023 and 2024"), ((2025,), "2025")):
        part = base[hot & base.year.isin(yrs)]
        rows += h4_fit(part, "td_mean", "t_mean", "t_max", f"split: hot days {name}")
    rows += h4_fit(
        p[(p.t_mean >= HOT)], "td_mean", "t_mean", "t_max", "all sites incl. CHP, hot days"
    )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------


def cerra_fetch_summary() -> dict:
    """Tiles, volume and time of the CERRA time-series pull (tiles log), grid-point distance
    (tile points) and the series' first and last day (interim table)."""
    base = INTERIM_DIR.parent / "external" / "weather" / "cerra"
    log, pts = base / "tiles_log.jsonl", base / "tile_points.parquet"
    if not log.exists():
        return {}
    ev = pd.DataFrame([json.loads(x) for x in log.read_text().splitlines() if x.strip()])
    ok = ev[ev.status.eq("ok")].drop_duplicates("tile", keep="last")
    if ok.empty:
        return {}
    at = pd.to_datetime(ok["at"])
    out = {
        "tiles": int(len(ok)),
        "mb_downloaded": float(ok.bytes.sum() / 1e6),
        "seconds_per_tile_median": float(ok.seconds.median()),
        "minutes": float((at.max() - at.min()).total_seconds() / 60 + ok.seconds.iloc[0] / 60),
        "failed_events": int(ev.status.eq("failed").sum()),
    }
    if pts.exists():
        p = pd.read_parquet(pts)
        out["sites"] = int(len(p))
        out["median_distance_km"] = float(p.distance_km.median())
        out["max_distance_km"] = float(p.distance_km.max())
    tab = INTERIM_DIR / "cerra_sites.parquet"
    if tab.exists():
        t = pd.read_parquet(tab, columns=["datetime"]).datetime
        out["first"], out["last"] = str(t.min()), str(t.max())
    return out


def native_check(sites: pd.DataFrame) -> dict:
    """The regridded time-series CERRA (0.05 degree) against CERRA on its native Lambert grid,
    at the same 3-hourly times and sites, for the months fetched natively."""
    base = INTERIM_DIR.parent / "external" / "weather" / "cerra"
    files = sorted((base / "sites").glob("*.parquet"))
    tiles = INTERIM_DIR / "cerra_sites.parquet"
    if not files or not tiles.exists():
        return {}
    nat = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    reg = pd.read_parquet(tiles, columns=["site_code", "datetime", "t2m", "rh2m"])
    m = nat.merge(reg, on=["site_code", "datetime"], suffixes=("_native", "_regridded"))
    m = m[m.site_code.isin(sites.site_code)]
    d = m.t2m_regridded - m.t2m_native
    day = m.assign(date=london_date(m.datetime)).groupby(["site_code", "date"])
    dd = day.t2m_regridded.mean() - day.t2m_native.mean()
    site_bias = d.groupby(m.site_code).mean()
    out = {
        "months": [f.stem for f in files],
        "site_times": int(len(m)),
        "sites": int(m.site_code.nunique()),
        "bias_c": float(d.mean()),
        "mae_c": float(d.abs().mean()),
        "corr": float(np.corrcoef(m.t2m_regridded, m.t2m_native)[0, 1]),
        "daily_mean_mae_c": float(dd.abs().mean()),
        "site_bias_abs_max_c": float(site_bias.abs().max()),
        "rh_mae_pct": float((m.rh2m_regridded - m.rh2m_native).abs().mean()),
    }
    pts = base / "points.parquet"
    if pts.exists():
        out["native_distance_km_median"] = float(pd.read_parquet(pts).distance_km.median())
    out.update(native_h2(nat, reg, sites))
    pd.DataFrame([out]).drop(columns="months").to_csv(OUT / "native_check.csv", index=False)
    print("native check:", out)
    return out


def native_h2(nat: pd.DataFrame, reg: pd.DataFrame, sites: pd.DataFrame) -> dict:
    """H2 on the native grid: slope of the night (00 and 03 UTC) CERRA-minus-ERA5 offset per
    doubling of density over the natively fetched months, native and regridded CERRA side by
    side (same sites, times and ERA5)."""
    e = pd.read_parquet(
        INTERIM_DIR / "weather_reanalysis.parquet", columns=["site_code", "datetime", "t2m"]
    )
    e["datetime"] = pd.to_datetime(e.datetime, utc=True)
    e = e[e.datetime.dt.hour.isin(NIGHT_UTC)].assign(era5=e.t2m - 273.15)
    out, rng = {}, np.random.default_rng(SEED)
    for name, frame in (("native", nat), ("regridded", reg)):
        f = frame[frame.datetime.dt.hour.isin(NIGHT_UTC)]
        f = f[f.datetime.isin(nat.datetime)]
        m = f.merge(e[["site_code", "datetime", "era5"]], on=["site_code", "datetime"])
        per = (m.t2m - m.era5).groupby(m.site_code).mean().rename("night").reset_index()
        per = per.merge(sites, on="site_code")
        per["log2_density"] = np.log2(per.density_km2)
        r = slope_boot(per, "night", "log2_density", rng)
        out[f"night_slope_{name}"] = float(r["slope"])
        out[f"night_slope_{name}_lo"] = float(r["lo"])
        out[f"night_slope_{name}_hi"] = float(r["hi"])
    return out


def alignment_check(th, sites, y_local, t1, t4) -> dict:
    """The H1 primary rows and the H4 primary fit again with the meter stamps converted from
    UTC (the earlier, wrong reading), to show what the corrected alignment changed."""
    global STORED_IS_LOCAL
    keep, STORED_IS_LOCAL = STORED_IS_LOCAL, False
    try:
        y_utc = daily_import()
    finally:
        STORED_IS_LOCAL = keep
    rows = []
    if len(t1) and "CERRA" in set(th.source):
        pred = h1_predictions(y_utc, th, ["ERA5", "CERRA"])
        for name, m in (
            ("all days", None),
            ("hot days", pred.t_ref >= HOT),
            ("cold days", pred.t_ref <= COLD),
        ):
            r, _ = paired_rmse(pred, "ERA5", "CERRA", mask=m, sites=sites)
            new = t1[(t1.role == "primary") & (t1.subset == name) & ~t1.demeaned].iloc[0]
            rows.append(
                dict(
                    test="H1 change in RMSE (%)",
                    subset=name,
                    stamps_as_local=float(new.change_pct),
                    stamps_from_utc=r["change_pct"],
                )
            )
    p_utc = residual_panel(y_utc, th, sites)
    spec = "primary: ERA5 dew point, hot days"
    old4 = pd.DataFrame(
        h4_fit(
            p_utc[p_utc.no_chp.astype(bool) & (p_utc.t_mean >= HOT)],
            "td_mean",
            "t_mean",
            "t_max",
            spec,
        )
    )
    for term in old4.term:
        new = t4[(t4.spec == spec) & (t4.term == term)].iloc[0]
        rows.append(
            dict(
                test="H4 % for each 1 C dew point",
                subset=term,
                stamps_as_local=float(new.estimate),
                stamps_from_utc=float(old4[old4.term == term].estimate.iloc[0]),
            )
        )
    out = pd.DataFrame(rows)
    out["difference"] = out.stamps_as_local - out.stamps_from_utc
    out.to_csv(OUT / "alignment_check.csv", index=False)
    print(out.round(3).to_string())
    return {"max_abs_difference": float(out.difference.abs().max()), "rows": len(out)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sites = site_info()
    th = thermometers()
    th = th[th.site_code.isin(sites.site_code)]
    y = daily_import()
    summary = {
        "sources": sorted(th.source.unique().tolist()),
        "train": ["2022-12-07", str(TRAIN_END.date())],
        "test": [str(TEST_START.date()), str(y.date.max().date())],
        "hdd_base": HDD_BASE,
        "cdd_base": CDD_BASE,
        "hot_c": HOT,
        "cold_c": COLD,
        "draws": DRAWS,
    }
    cov = th.groupby("source").agg(
        sites=("site_code", "nunique"), first=("date", "min"), last=("date", "max")
    )
    summary["coverage"] = {
        k: {"sites": int(r.sites), "first": str(r["first"].date()), "last": str(r["last"].date())}
        for k, r in cov.iterrows()
    }
    print(cov)
    summary["cerra"] = cerra_fetch_summary()

    t1, per_site, counts = h1(y, th, sites)
    if len(t1):
        t1.to_csv(OUT / "h1_rmse.csv", index=False)
        per_site.to_csv(OUT / "h1_sites.csv", index=False)
        summary["h1_counts"] = counts
        print(t1[t1.demeaned.eq(False)].drop(columns=["a", "demeaned"]).round(2).to_string())

    panel_sites = sorted(
        pd.read_parquet(FACTORS / "site_days.parquet", columns=["site"]).site.unique()
    )
    t2, s2, c2 = h2(th, sites, panel_sites)
    t2.to_csv(OUT / "h2_offset_slopes.csv", index=False)
    s2.to_csv(OUT / "h2_site_offsets.csv", index=False)
    c2.to_csv(OUT / "h2_offset_by_class.csv", index=False)
    print(t2[t2.scope.eq("all 134 sites")].round(3).to_string())

    c3, t3 = h3(th)
    if c3:
        summary["h3"] = c3
        t3.to_csv(OUT / "h3_extra_error.csv", index=False)
        print(json.dumps(c3, indent=1))
        print(t3.round(2).to_string())

    p = residual_panel(y, th, sites)
    t4 = h4(p)
    t4.to_csv(OUT / "h4_humidity.csv", index=False)
    print(t4.round(3).to_string())
    summary["alignment"] = alignment_check(th, sites, y, t1, t4)
    summary["native_check"] = native_check(sites)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("wrote", OUT)


def checks():
    """Re-run only H3 (with its pooled check) and the native-grid check; update summary.json."""
    sites = site_info()
    th = thermometers()
    th = th[th.site_code.isin(sites.site_code)]
    summary = json.loads((OUT / "summary.json").read_text())
    c3, t3 = h3(th)
    summary["h3"] = c3
    t3.to_csv(OUT / "h3_extra_error.csv", index=False)
    print(t3.round(2).to_string())
    summary["native_check"] = native_check(sites)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=("all", "checks"))
    checks() if ap.parse_args().stage == "checks" else main()
