"""What flexibility is worth at each site, in pounds and kilowatts.

Four questions on the half-hourly panel, all answered from the meter and public prices:

1. **Bill anatomy.** What a site's load shape costs at the wholesale index: the price it pays per
   kWh against the time-average price (the shape premium), and how much of its energy falls in
   the working-day red band (16:00-19:00), where distribution charges sit.
2. **Battery arbitrage.** The value of one kW of two-hour battery cycled against each price case
   with perfect knowledge of the day's prices: a linear programme per day. That is exact for
   Agile, which is published the day before, and an upper bound for the market index, which is
   known only after delivery. The value belongs to the price series, not to the site; the site only
   enters through the no-export limit, which is checked.
3. **Rooftop solar against the real load.** Generation per kWp from ERA5 surface solar radiation
   at the site (performance ratio 0.8 on the horizontal irradiance), sized relative to the site's
   mean demand: self-consumption, the share of demand covered, exports and the wholesale value.
4. **What a forecast is worth.** Peak shaving is the one use where the load forecast matters. A
   battery (20 % of mean demand, two hours) is run against a threshold set from the day-ahead
   forecast and then controlled in real time on the actual load; the realised cut in the day's
   peak is compared with the cut under perfect foresight, for every forecasting model of the
   proof of concept and for thresholds planned on the median or on an upper quantile.

Price cases (p/kWh): the Elexon market index (``wholesale``); the same plus a red-band unit charge
of 2, 5 or 10 p/kWh (scenario values: the real rates differ by network area and voltage and are
not in the project); and the Octopus Agile tariff of the site's region, a published retail
half-hourly tariff with its own peak adder.

Outputs in ``code/reports/flexibility/``.
"""

from __future__ import annotations

import json
import warnings

import holidays
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from ..config import GEO_DIR, INTERIM_DIR, PROCESSED_DIR, PROJECT_ROOT
from ..data.prices import load_mid
from ..logging_utils import get_logger
from . import weather_response as wr

logger = get_logger(__name__)

OUT_DIR = PROJECT_ROOT / "code" / "reports" / "flexibility"
POC = PROJECT_ROOT / "code" / "reports" / "poc"
TZ = "Europe/London"
RED_HOURS = (16, 17, 18)
RED_ADDERS = (2.0, 5.0, 10.0)  # p/kWh, scenario values
YEARS = ("2023/24", "2024/25", "2025/26")
MIN_COVERAGE = 0.9
ROUND_TRIP = 0.85
DURATION_H = 2.0
BATTERY_SHARE = 0.2  # battery power as a share of the site's mean demand
PERFORMANCE_RATIO = 0.8
SOLAR_SIZES = (0.25, 0.5, 1.0, 2.0, 4.0)  # kWp per kW of mean demand
FORECAST_MODELS = {
    "seasonal_naive": ("forecasts_baselines.parquet", "seasonal_naive"),
    "profile_quantiles": ("forecasts_baselines.parquet", "profile_quantiles"),
    "lightgbm_ifs": ("forecasts_lightgbm_ifs.parquet", None),
    "tabpfn_ts_ifs": ("forecasts_tabpfn_ts_ifs.parquet", None),
    "timesfm3_ifs": ("forecasts_timesfm3_ifs.parquet", None),
    "chronos2": ("forecasts_chronos2.parquet", None),
    "chronos2_ifs": ("forecasts_chronos2_ifs.parquet", None),
}
PLAN_QUANTILES = ("q50", "q60", "q70", "q80", "q90")


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def demand() -> pd.DataFrame:
    """Half-hourly site demand in kW (UTC index)."""
    w = pd.read_parquet(PROCESSED_DIR / "elec" / "site" / "wide_raw.parquet") * 2.0
    w.index = pd.to_datetime(w.index, utc=True)
    return w


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Local date and hour, working-day and red-band flags and the financial year of each
    half-hour."""
    local = index.tz_convert(TZ)
    date = local.normalize().tz_localize(None)
    hol = set(holidays.UK(subdiv="ENG", years=range(local.year.min(), local.year.max() + 1)))
    working = (local.dayofweek < 5) & ~np.isin(date.date, list(hol))
    start = np.where(local.month >= 4, local.year, local.year - 1)
    fy = np.array([f"{y}/{str(y + 1)[2:]}" for y in start])
    return pd.DataFrame(
        {
            "date": date,
            "hour": local.hour,
            "working": working,
            "red": working & np.isin(local.hour, RED_HOURS),
            "fy": fy,
        },
        index=index,
    )


def price_cases(index: pd.DatetimeIndex, cal: pd.DataFrame) -> pd.DataFrame:
    """Price in p/kWh per half-hour for every case; Agile one column per region."""
    mid = load_mid().set_index("datetime")["price_gbp_mwh"].reindex(index) / 10.0
    out = {"wholesale": mid}
    for a in RED_ADDERS:
        out[f"wholesale + red {a:g}p"] = mid + a * cal["red"].to_numpy()
    agile = pd.read_parquet(
        INTERIM_DIR / "prices_agile.parquet", columns=["datetime", "region", "rate_exc_vat"]
    )
    agile["datetime"] = pd.to_datetime(agile["datetime"], utc=True)
    ag = agile.pivot_table(index="datetime", columns="region", values="rate_exc_vat")
    for r in ag.columns:
        out[f"Agile {r}"] = ag[r].reindex(index)
    return pd.DataFrame(out, index=index)


def site_table(w: pd.DataFrame) -> pd.DataFrame:
    geo = pd.read_parquet(GEO_DIR / "sites_geo.parquet").set_index("site_code")
    t = pd.DataFrame(index=w.columns)
    t["group"] = wr.site_groups().reindex(t.index)
    t["region"] = geo["gsp_group"].reindex(t.index)
    t["site_name"] = geo["site_name"].reindex(t.index)
    t["mean_kw"] = w.mean()
    return t


# --------------------------------------------------------------------------- #
# 1. Bill anatomy
# --------------------------------------------------------------------------- #


def bill_anatomy(w: pd.DataFrame, cal: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """Per site and financial year: energy, wholesale cost, price paid against the time-average
    price, and the red-band share of energy."""
    rows = []
    p = price.to_numpy()
    for fy in YEARS:
        m = (cal["fy"] == fy).to_numpy() & np.isfinite(p)
        if not m.any():
            continue
        x, pm, red = w.to_numpy()[m], p[m], cal["red"].to_numpy()[m]
        ok = np.isfinite(x)
        cover = ok.mean(axis=0)
        kwh = np.where(ok, x, 0.0) * 0.5
        energy = kwh.sum(axis=0)
        cost = (kwh * pm[:, None]).sum(axis=0) / 100.0
        time_mean = np.where(ok, pm[:, None], 0.0).sum(axis=0) / np.maximum(ok.sum(axis=0), 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            paid = 100.0 * cost / energy
            red_share = kwh[red].sum(axis=0) / energy
            red_time = (ok & red[:, None]).sum(axis=0) / np.maximum(ok.sum(axis=0), 1)
        for j, s in enumerate(w.columns):
            if cover[j] < MIN_COVERAGE or energy[j] <= 0:
                continue
            scale = 1.0 / cover[j]  # to a full year
            rows.append(
                {
                    "site_code": s,
                    "fy": fy,
                    "coverage": cover[j],
                    "mwh": energy[j] * scale / 1000.0,
                    "wholesale_cost_gbp": cost[j] * scale,
                    "paid_p_kwh": paid[j],
                    "time_mean_p_kwh": time_mean[j],
                    "shape_premium_pct": 100.0 * (paid[j] / time_mean[j] - 1.0),
                    "red_share_energy": red_share[j],
                    "red_share_time": red_time[j],
                    "red_mwh": kwh[red, j].sum() * scale / 1000.0,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Battery arbitrage
# --------------------------------------------------------------------------- #


def _lp_matrices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """State-of-charge and binary mode-exclusivity bounds for a 1 kW battery over n half-hours:
    variables [charge (n), discharge (n), is_charging_binary (n)]. Enforces charge_t <= z_t and
    discharge_t <= 1 - z_t so simultaneous charging and discharging in the same half-hour is
    physically impossible even during negative-price intervals."""
    low = np.tril(np.ones((n, n))) * 0.5
    z_zero = np.zeros((n, n))
    soc = np.hstack([low * ROUND_TRIP, -low, z_zero])  # kWh stored after each half-hour
    eye = np.eye(n)
    mode_c = np.hstack([eye, z_zero, -eye])  # charge_t - z_t <= 0
    mode_d = np.hstack([z_zero, eye, eye])  # discharge_t + z_t <= 1
    a_ub = np.vstack([soc, -soc, mode_c, mode_d])
    b_ub = np.r_[np.full(n, DURATION_H), np.zeros(n), np.zeros(n), np.ones(n)]
    return a_ub, b_ub


def battery_day(price: np.ndarray) -> tuple[float, np.ndarray]:
    """Best cycle of a 1 kW, ``DURATION_H`` h battery over one day of prices (p/kWh), starting
    empty with mutually exclusive charge/discharge modes: value in GBP per kW and net discharge."""
    n = len(price)
    a_ub, b_ub = _lp_matrices(n)
    c = np.r_[price * 0.5 / 100.0, -price * 0.5 / 100.0, np.zeros(n)]
    integrality = np.r_[np.zeros(2 * n, dtype=int), np.ones(n, dtype=int)]
    r = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, 1.0), integrality=integrality, method="highs")
    if r.status != 0:
        return 0.0, np.zeros(n)
    return float(-r.fun), r.x[n : 2 * n] - r.x[:n]


def battery_unit(prices: pd.DataFrame, cal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily value of the unit battery under every price case, and its net-discharge schedules."""
    from joblib import Parallel, delayed

    days = cal.groupby("date", sort=True).indices

    def one(case: str):
        p = prices[case].to_numpy()
        vals, sched = [], np.full(len(p), np.nan)
        for d, idx in days.items():
            pd_ = p[idx]
            if len(idx) < 46 or not np.isfinite(pd_).all():
                continue
            v, net = battery_day(pd_)
            vals.append((case, d, v, float(np.clip(net, 0, None).sum() * 0.5 / DURATION_H)))
            sched[idx] = net
        return vals, sched

    res = Parallel(n_jobs=min(16, len(prices.columns)))(delayed(one)(c) for c in prices.columns)
    daily = pd.DataFrame(
        [v for vals, _ in res for v in vals], columns=["case", "date", "value_gbp_kw", "cycles"]
    )
    sched = pd.DataFrame(
        {c: s for c, (_, s) in zip(prices.columns, res, strict=True)}, index=prices.index
    )
    return daily, sched


def battery_annual(daily: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    fy = cal.drop_duplicates("date").set_index("date")["fy"]
    d = daily.assign(fy=daily["date"].map(fy))
    g = d[d["fy"].isin(YEARS)].groupby(["case", "fy"])
    out = g.agg(days=("date", "size"), value=("value_gbp_kw", "sum"), cycles=("cycles", "mean"))
    out["value_gbp_kw_year"] = out["value"] * 365.0 / out["days"]
    out["value_gbp_kwh_year"] = out["value_gbp_kw_year"] / DURATION_H
    return out.drop(columns="value").reset_index()


def battery_sites(
    w: pd.DataFrame, sites: pd.DataFrame, annual: pd.DataFrame, sched: pd.DataFrame, fy: str
) -> pd.DataFrame:
    """Each site's battery (``BATTERY_SHARE`` of mean demand, two hours) under three cases: annual
    value and the share of its discharge that would exceed the site's load (exports)."""
    a = annual[annual["fy"] == fy].set_index("case")["value_gbp_kw_year"]
    rows = []
    x = w.to_numpy()
    for j, s in enumerate(w.columns):
        p_kw = BATTERY_SHARE * sites.loc[s, "mean_kw"]
        if not np.isfinite(p_kw) or p_kw <= 0:
            continue
        row = {"site_code": s, "battery_kw": p_kw, "battery_kwh": p_kw * DURATION_H}
        cases = {"wholesale": "wholesale", "red5": "wholesale + red 5p"}
        if isinstance(sites.loc[s, "region"], str) and f"Agile {sites.loc[s, 'region']}" in a.index:
            cases["agile"] = f"Agile {sites.loc[s, 'region']}"
        for k, case in cases.items():
            row[f"value_{k}_gbp_year"] = a.get(case, np.nan) * p_kw
            net = sched[case].to_numpy() * p_kw
            ok = np.isfinite(net) & np.isfinite(x[:, j])
            out = np.clip(net[ok], 0, None)
            row[f"export_share_{k}"] = (
                float(np.clip(net[ok] - x[ok, j], 0, None).sum() / out.sum()) if out.sum() else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Rooftop solar
# --------------------------------------------------------------------------- #


def pv_per_kwp(sites: list[str], index: pd.DatetimeIndex) -> pd.DataFrame:
    """Half-hourly generation in kW per kWp from ERA5 surface solar radiation at the site. ERA5
    radiation at an hour is the energy of the hour before it, spread here over its two
    half-hours."""
    r = pd.read_parquet(
        INTERIM_DIR / "weather_reanalysis.parquet", columns=["site_code", "datetime", "ssrd"]
    )
    r = r[r["site_code"].isin(sites)]
    wide = r.pivot_table(index="datetime", columns="site_code", values="ssrd")
    wide.index = pd.to_datetime(wide.index, utc=True)
    kw = wide / 3.6e6 * PERFORMANCE_RATIO  # mean kW per kWp over the hour ending at the stamp
    a = kw.copy()
    a.index = a.index - pd.Timedelta(minutes=60)
    b = kw.copy()
    b.index = b.index - pd.Timedelta(minutes=30)
    return pd.concat([a, b]).sort_index().reindex(index)


def solar_sites(
    w: pd.DataFrame, cal: pd.DataFrame, price: pd.Series, sites: pd.DataFrame, fy: str
) -> pd.DataFrame:
    """Per site without CHP and array size: generation, self-consumption, exports and value."""
    m = (cal["fy"] == fy).to_numpy()
    keep = [
        s
        for s in w.columns
        if sites.loc[s, "group"] != "on-site CHP" and w[s][m].notna().mean() >= MIN_COVERAGE
    ]
    pv = pv_per_kwp(keep, w.index)
    keep = [s for s in keep if s in pv.columns and pv[s][m].notna().mean() > 0.99]
    p = price.to_numpy()[m]
    rows = []
    for s in keep:
        load = w[s].to_numpy()[m]
        unit = pv[s].to_numpy()[m]
        ok = np.isfinite(load) & np.isfinite(unit) & np.isfinite(p)
        load, unit, pp = load[ok], unit[ok], p[ok]
        mean_kw = load.mean()
        for k in SOLAR_SIZES:
            gen = unit * k * mean_kw
            used = np.minimum(gen, load)
            rows.append(
                {
                    "site_code": s,
                    "group": sites.loc[s, "group"],
                    "size": k,
                    "kwp": k * mean_kw,
                    "yield_kwh_kwp": unit.mean() * 8760.0,
                    "self_consumption": used.sum() / gen.sum(),
                    "demand_covered": used.sum() / load.sum(),
                    "export_share": 1.0 - used.sum() / gen.sum(),
                    "capture_ratio": (gen * pp).sum() / gen.sum() / pp.mean(),
                    "value_gbp_kwp_year": (used * pp).sum()
                    * 0.5
                    / 100.0
                    / (k * mean_kw)
                    * (17520.0 / len(load)),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. What a forecast is worth: peak shaving
# --------------------------------------------------------------------------- #


def _feasible(theta, load, p_kw, e_kwh, soc0=None) -> np.ndarray:
    """Whether the battery (full, or at ``soc0`` kWh) can hold import at or below theta through
    each row of ``load``."""
    soc = e_kwh.copy() if soc0 is None else soc0.copy()
    ok = np.ones(len(theta), dtype=bool)
    for t in range(load.shape[1]):
        over = load[:, t] - theta
        need = np.clip(over, 0, None)
        ok &= need <= p_kw + 1e-9
        ok &= need * 0.5 <= soc + 1e-9
        soc = soc - np.minimum(need * 0.5, soc)
        charge = np.clip(np.minimum(p_kw, -over), 0, None)
        soc = soc + np.minimum(charge * 0.5 * ROUND_TRIP, e_kwh - soc)
    return ok


def plan_threshold(load, p_kw, e_kwh, iters: int = 40, soc0=None) -> np.ndarray:
    """Lowest import ceiling the battery can hold through each row of ``load`` (kW); the battery
    starts full, or at ``soc0`` kWh for a plan made during the day."""
    hi = np.nanmax(load, axis=1)
    lo = np.clip(hi - p_kw, 0, None)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = _feasible(mid, load, p_kw, e_kwh, soc0)
        hi = np.where(f, mid, hi)
        lo = np.where(f, lo, mid)
    return hi


def realised_peak(theta, load, p_kw, e_kwh, soc0=None, return_soc: bool = False):
    """Peak import when the battery defends ``theta`` in real time on the actual load. With
    ``return_soc`` the state of charge at the end comes back too, so a day can be run in two
    parts with a new threshold for the second."""
    soc = e_kwh.copy() if soc0 is None else soc0.copy()
    peak = np.zeros(len(theta))
    for t in range(load.shape[1]):
        over = load[:, t] - theta
        dis = np.minimum(np.minimum(np.clip(over, 0, None), p_kw), soc / 0.5)
        charge = np.minimum(
            np.clip(np.minimum(p_kw, -over), 0, None), (e_kwh - soc) / (0.5 * ROUND_TRIP)
        )
        soc = soc - dis * 0.5 + charge * 0.5 * ROUND_TRIP
        peak = np.maximum(peak, load[:, t] - dis + charge)
    return (peak, soc) if return_soc else peak


def load_forecasts(name: str, models=FORECAST_MODELS) -> pd.DataFrame:
    file, model = models[name]
    f = pd.read_parquet(POC / file)
    if model is not None:
        f = f[f["model"] == model]
    for c in ("origin", "target"):
        f[c] = pd.to_datetime(f[c], utc=True)
    return f


def forecast_value(w: pd.DataFrame, models=FORECAST_MODELS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Peak cut achieved with a forecast-set threshold against the cut under perfect foresight,
    per model and planning quantile, on the proof-of-concept site-days."""
    actual = w.stack().rename("actual").rename_axis(["target", "site_code"]).reset_index()  # kW
    site_rows, rows = [], []
    for name in models:
        f = load_forecasts(name, models).merge(actual, on=["target", "site_code"], how="left")
        f = f.sort_values(["site_code", "origin", "target"])
        f["slot"] = f.groupby(["site_code", "origin"]).cumcount()
        n_slots = int(f["slot"].max()) + 1
        key = f[["site_code", "origin"]].drop_duplicates().reset_index(drop=True)
        key["row"] = np.arange(len(key))
        f = f.merge(key, on=["site_code", "origin"])

        n_rows = len(key)

        def mat(col, f=f, n_rows=n_rows, n_slots=n_slots):
            a = np.full((n_rows, n_slots), np.nan)
            a[f["row"].to_numpy(), f["slot"].to_numpy()] = f[col].to_numpy()
            return a

        act = mat("actual")
        good = np.isfinite(act).all(axis=1)
        mean_kw = key["site_code"].map(w.mean()).to_numpy()
        p_kw = BATTERY_SHARE * mean_kw
        e_kwh = p_kw * DURATION_H
        best = plan_threshold(act[good], p_kw[good], e_kwh[good])
        raw_peak = act[good].max(axis=1)
        perfect = raw_peak - best
        point = mat("point")[good] * 2.0  # forecasts are kWh per half-hour
        nmae = np.nanmean(np.abs(point - act[good]), axis=1) / mean_kw[good]
        plans = {"point": point}
        for q in PLAN_QUANTILES:
            if q in f.columns and f[q].notna().any():
                fq = mat(q)[good] * 2.0
                if not np.allclose(fq, point, equal_nan=True):  # point-only models repeat the point
                    plans[q] = fq
        for plan, fc in plans.items():
            usable = np.isfinite(fc).all(axis=1)
            theta = plan_threshold(fc[usable], p_kw[good][usable], e_kwh[good][usable])
            got = raw_peak[usable] - realised_peak(
                theta, act[good][usable], p_kw[good][usable], e_kwh[good][usable]
            )
            d = key[good][usable].assign(
                model=name,
                plan=plan,
                achieved_kw=got,
                perfect_kw=perfect[usable],
                raw_peak_kw=raw_peak[usable],
                nmae=nmae[usable],
            )
            site_rows.append(d)
            rows.append(
                {
                    "model": name,
                    "plan": plan,
                    "site_days": int(usable.sum()),
                    "nmae_pct": 100.0 * float(np.mean(nmae[usable])),
                    "captured_share": float(got.sum() / perfect[usable].sum()),
                    "median_site_day_share": float(
                        np.median(got / np.maximum(perfect[usable], 1e-9))
                    ),
                    "peak_cut_pct": 100.0 * float(np.mean(got / raw_peak[usable])),
                    "perfect_cut_pct": 100.0 * float(np.mean(perfect[usable] / raw_peak[usable])),
                    "failed_share": float(np.mean(got < 0.05 * perfect[usable])),
                }
            )
    return pd.DataFrame(rows), pd.concat(site_rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #


def _site_reactive_ratio(sites: list[str]) -> tuple[pd.Series, int]:
    """Empirical peak-hour |Q|/P ratio from paired active (type 1) and reactive (types 8, 10)
    meter registers across 2024/25-2025/26 where available, defaulting to tan(arccos(0.95)) = 0.3287
    elsewhere. Returns (tan_phi_series, n_measured_sites)."""
    import pyarrow.parquet as pq

    from ..data.loaders import find_source_file

    default_tan = float(np.tan(np.arccos(0.95)))
    out = pd.Series(default_tan, index=sites, dtype="float64")
    measured = 0
    try:
        meters = pd.read_parquet(PROCESSED_DIR / "elec" / "meter" / "series_index.parquet")
        meters = meters[meters["site_code"].isin(sites) & meters["coverage_in_grid"].ge(0.1)]
        singles = meters[~meters["site_code"].duplicated(keep=False)]
        if singles.empty:
            return out, 0
        rows = (
            pq.read_table(
                find_source_file(),
                columns=["site_code", "mpxn", "datetime", "reading_type", "consumption"],
                filters=[
                    ("mpxn", "in", singles["series_id"].tolist()),
                    ("energy_type", "=", "elec"),
                    ("datetime", ">=", pd.Timestamp("2024-04-01", tz="UTC")),
                    ("datetime", "<", pd.Timestamp("2026-04-01", tz="UTC")),
                    ("reading_type", "in", ["1", "8", "10"]),
                ],
            )
            .to_pandas()
            .drop_duplicates(["mpxn", "datetime", "reading_type"])
        )
        if rows.empty:
            return out, 0
        rows["reading_type"] = rows["reading_type"].astype(str)
        piv = rows.pivot(
            index=["site_code", "datetime"], columns="reading_type", values="consumption"
        )
        piv = piv.reindex(columns=["1", "8", "10"]).fillna(0.0)
        piv = piv[piv["1"] > 0]
        q_arr = np.maximum(
            np.abs(piv["8"].to_numpy() - piv["10"].to_numpy()),
            piv[["8", "10"]].max(axis=1).to_numpy(),
        )
        piv = piv.assign(q_net=q_arr)
        for sc, g in piv.groupby(level="site_code"):
            p_vals = g["1"].to_numpy(dtype="float64")
            q_vals = g["q_net"].to_numpy(dtype="float64")
            if len(p_vals) >= 1000 and float((q_vals > 0).mean()) > 0.05:
                # Top-decile active load periods determine monthly billing kVA
                top = p_vals >= np.quantile(p_vals, 0.9)
                ratio = float(np.median(q_vals[top] / p_vals[top]))
                out.loc[sc] = float(np.clip(ratio, 0.0, 1.0))
                measured += 1
    except Exception as exc:
        logger.warning("Reactive ratio fallback to PF=0.95: %s", exc)
    return out, measured


def monthly_billing_value() -> tuple[pd.DataFrame, dict]:
    """Evaluate continuous carried-SoC (including 16:30->00:00 lead-gap SoC forecasting) and
    monthly billing-period maximum demand reduction (active kW and reactive-adjusted kVA) across
    the 2024-01 to 2026-04 whole-record Chronos-2 + IFS forecast replay."""
    from . import forecast_anatomy as fa
    from . import forecast_record as fr

    rec_path = (
        PROJECT_ROOT / "code" / "reports" / "forecast_anatomy" / "forecasts_record_ifs.parquet"
    )
    if not rec_path.exists():
        return pd.DataFrame(), {}
    _, panel = fa.poc_panel()
    f = pd.read_parquet(rec_path, columns=["site_code", "target", "q50", "q70"])
    actual = fa.actual_long(panel)
    m = (
        f.merge(actual, on=["target", "site_code"], how="inner")
        .dropna(subset=["y", "q50"])
        .sort_values(["site_code", "day", "target"])
    )
    m["slot"] = m.groupby(["site_code", "day"]).cumcount()
    m = m[m.groupby(["site_code", "day"])["slot"].transform("size") == 48]
    m = m.merge(fr.context_ok(panel), on=["day", "site_code"], how="left")
    m = m[m["context_ok"].fillna(False).astype(bool)]

    days = pd.date_range(m["day"].min(), m["day"].max(), freq="D")
    sites = sorted(m["site_code"].unique())
    di, si = days.get_indexer(m["day"]), pd.Index(sites).get_indexer(m["site_code"])
    Y = np.full((len(days), len(sites), 48), np.nan, "float64")
    F50 = np.full((len(days), len(sites), 48), np.nan, "float64")
    F70 = np.full((len(days), len(sites), 48), np.nan, "float64")
    Y[di, si, m["slot"].to_numpy()] = m["y"].to_numpy() * 2.0
    F50[di, si, m["slot"].to_numpy()] = m["q50"].to_numpy() * 2.0
    F70[di, si, m["slot"].to_numpy()] = m["q70"].to_numpy() * 2.0

    # Size hardware strictly on pre-2024 demand to prevent future sizing leakage
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_kw = np.nanmean(Y[days.year == 2023], axis=(0, 2))
    valid = np.isfinite(mean_kw) & (mean_kw > 0)
    ev = (days >= "2024-01-01") & (days <= "2026-04-30")
    days_ev = days[ev]
    sites_ev = [s for s, ok in zip(sites, valid, strict=True) if ok]
    Y_ev, F50_ev, F70_ev = Y[ev][:, valid], F50[ev][:, valid], F70[ev][:, valid]
    p_kw = BATTERY_SHARE * mean_kw[valid]
    e_kwh = DURATION_H * p_kw
    tan_series, n_measured_pf = _site_reactive_ratio(sites_ev)
    tan_phi = tan_series.to_numpy()
    pf_measured_median = float(np.median(1.0 / np.hypot(1.0, tan_phi)))

    D, S, _ = Y_ev.shape
    ok_all = np.isfinite(Y_ev).all(axis=2) & np.isfinite(F50_ev).all(axis=2)
    raw_pk = np.where(ok_all, np.nanmax(Y_ev, axis=2), np.nan)
    perf_daily = np.full((D, S), np.nan)
    res50_pk = np.full((D, S), np.nan)
    car50_pk = np.full((D, S), np.nan)
    car70_pk = np.full((D, S), np.nan)
    end_soc50 = np.full((D, S), np.nan)

    # Track actual SoC at midnight AND 16:30 D-1 forecasted midnight SoC (slots 33..47 of D-1)
    soc50_true, soc70_true = e_kwh.copy(), e_kwh.copy()
    soc50_hat, soc70_hat = e_kwh.copy(), e_kwh.copy()

    for d in range(D):
        ok = ok_all[d]
        if ok.any():
            perf_daily[d, ok] = plan_threshold(Y_ev[d, ok], p_kw[ok], e_kwh[ok])
            th_r50 = plan_threshold(np.maximum(F50_ev[d, ok], 0), p_kw[ok], e_kwh[ok])
            res50_pk[d, ok] = realised_peak(th_r50, Y_ev[d, ok], p_kw[ok], e_kwh[ok])

            # Plan D's ceiling at 16:30 D-1 using forecasted midnight SoC (soc50_hat), then execute on true soc50_true
            th_c50 = plan_threshold(
                np.maximum(F50_ev[d, ok], 0), p_kw[ok], e_kwh[ok], soc0=soc50_hat[ok]
            )
            pk50, new50 = realised_peak(
                th_c50, Y_ev[d, ok], p_kw[ok], e_kwh[ok], soc0=soc50_true[ok], return_soc=True
            )
            car50_pk[d, ok] = pk50
            end_soc50[d, ok] = new50 / e_kwh[ok]
            # At 16:30 on day d (slot 33), actual SoC through slot 32 is observed; slots 33..47 are forecasted
            _, soc_33 = realised_peak(
                th_c50, Y_ev[d, ok, :33], p_kw[ok], e_kwh[ok], soc0=soc50_true[ok], return_soc=True
            )
            _, next_hat50 = realised_peak(
                th_c50,
                np.maximum(F50_ev[d, ok, 33:], 0),
                p_kw[ok],
                e_kwh[ok],
                soc0=soc_33,
                return_soc=True,
            )
            soc50_true[ok] = new50
            soc50_hat[ok] = next_hat50

            th_c70 = plan_threshold(
                np.maximum(F70_ev[d, ok], 0), p_kw[ok], e_kwh[ok], soc0=soc70_hat[ok]
            )
            pk70, new70 = realised_peak(
                th_c70, Y_ev[d, ok], p_kw[ok], e_kwh[ok], soc0=soc70_true[ok], return_soc=True
            )
            car70_pk[d, ok] = pk70
            _, soc70_33 = realised_peak(
                th_c70, Y_ev[d, ok, :33], p_kw[ok], e_kwh[ok], soc0=soc70_true[ok], return_soc=True
            )
            _, next_hat70 = realised_peak(
                th_c70,
                np.maximum(F70_ev[d, ok, 33:], 0),
                p_kw[ok],
                e_kwh[ok],
                soc0=soc70_33,
                return_soc=True,
            )
            soc70_true[ok] = new70
            soc70_hat[ok] = next_hat70
        soc50_true[~ok] = e_kwh[~ok]
        soc50_hat[~ok] = e_kwh[~ok]
        soc70_true[~ok] = e_kwh[~ok]
        soc70_hat[~ok] = e_kwh[~ok]

    ym = days_ev.to_period("M")
    m_rows = []
    for per in ym.unique():
        idx = np.flatnonzero(ym == per)
        keep_s = np.flatnonzero(ok_all[idx].sum(axis=0) >= 25)
        if not len(keep_s):
            continue
        L_m = (
            np.where(ok_all[idx][:, keep_s, None], Y_ev[idx][:, keep_s, :], 0.0)
            .transpose(1, 0, 2)
            .reshape(len(keep_s), -1)
        )
        p_m = plan_threshold(L_m, p_kw[keep_s], e_kwh[keep_s])
        r_m = np.nanmax(raw_pk[idx][:, keep_s], axis=0)
        res50_m = np.nanmax(res50_pk[idx][:, keep_s], axis=0)
        car50_m = np.nanmax(car50_pk[idx][:, keep_s], axis=0)
        car70_m = np.nanmax(car70_pk[idx][:, keep_s], axis=0)
        # Apparent power kVA with unchanged reactive load Q = raw_peak * tan_phi (unity-PF battery)
        q_kvar = r_m * tan_phi[keep_s]
        raw_kva = np.hypot(r_m, q_kvar)
        perf_kva = np.hypot(p_m, q_kvar)
        car50_kva = np.hypot(car50_m, q_kvar)
        car70_kva = np.hypot(car70_m, q_kvar)
        for loc_i, j in enumerate(keep_s):
            m_rows.append(
                {
                    "month": str(per),
                    "site_code": sites_ev[j],
                    "raw_peak_kw": r_m[loc_i],
                    "perfect_cut_kw": r_m[loc_i] - p_m[loc_i],
                    "reset_q50_cut_kw": r_m[loc_i] - res50_m[loc_i],
                    "carried_q50_cut_kw": r_m[loc_i] - car50_m[loc_i],
                    "carried_q70_cut_kw": r_m[loc_i] - car70_m[loc_i],
                    "raw_peak_kva": raw_kva[loc_i],
                    "perfect_cut_kva": raw_kva[loc_i] - perf_kva[loc_i],
                    "carried_q50_cut_kva": raw_kva[loc_i] - car50_kva[loc_i],
                    "carried_q70_cut_kva": raw_kva[loc_i] - car70_kva[loc_i],
                }
            )
    mdf = pd.DataFrame(m_rows)
    daily_perf = (raw_pk - perf_daily)[ok_all].sum()
    summ = {
        "site_days": int(ok_all.sum()),
        "site_months": int(len(mdf)),
        "sites_measured_reactive_pf": int(n_measured_pf),
        "sites_total_eval": int(len(sites_ev)),
        "median_peak_power_factor": round(pf_measured_median, 3),
        "daily_reset_q50_capture_pct": round(
            float(100 * (raw_pk - res50_pk)[ok_all].sum() / daily_perf), 2
        ),
        "daily_carried_leadgap_q50_capture_pct": round(
            float(100 * (raw_pk - car50_pk)[ok_all].sum() / daily_perf), 2
        ),
        "daily_carried_leadgap_q70_capture_pct": round(
            float(100 * (raw_pk - car70_pk)[ok_all].sum() / daily_perf), 2
        ),
        "days_ending_soc_below_50pct": round(float(100 * np.nanmean(end_soc50 < 0.5)), 2),
        "monthly_kw_reset_q50_capture_pct": round(
            float(100 * mdf["reset_q50_cut_kw"].sum() / mdf["perfect_cut_kw"].sum()), 2
        ),
        "monthly_kw_carried_q50_capture_pct": round(
            float(100 * mdf["carried_q50_cut_kw"].sum() / mdf["perfect_cut_kw"].sum()), 2
        ),
        "monthly_kw_carried_q70_capture_pct": round(
            float(100 * mdf["carried_q70_cut_kw"].sum() / mdf["perfect_cut_kw"].sum()), 2
        ),
        "monthly_kva_carried_q50_capture_pct": round(
            float(100 * mdf["carried_q50_cut_kva"].sum() / mdf["perfect_cut_kva"].sum()), 2
        ),
        "monthly_kva_carried_q70_capture_pct": round(
            float(100 * mdf["carried_q70_cut_kva"].sum() / mdf["perfect_cut_kva"].sum()), 2
        ),
        "monthly_kva_raw_peak_reduction_q50_pct": round(
            float(100 * mdf["carried_q50_cut_kva"].sum() / mdf["raw_peak_kva"].sum()), 2
        ),
        "monthly_kva_raw_peak_reduction_q70_pct": round(
            float(100 * mdf["carried_q70_cut_kva"].sum() / mdf["raw_peak_kva"].sum()), 2
        ),
        "site_months_zero_cut_q50_pct": round(
            float(100 * (mdf["carried_q50_cut_kw"] <= 0.01 * mdf["perfect_cut_kw"]).mean()), 2
        ),
        "site_months_zero_cut_q70_pct": round(
            float(100 * (mdf["carried_q70_cut_kw"] <= 0.01 * mdf["perfect_cut_kw"]).mean()), 2
        ),
    }
    return mdf, summ


def run() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w = demand()
    cal = calendar(w.index)
    prices = price_cases(w.index, cal)
    sites = site_table(w)

    bill = bill_anatomy(w, cal, prices["wholesale"]).merge(
        sites[["group"]], left_on="site_code", right_index=True
    )
    bill.to_csv(OUT_DIR / "bill_anatomy.csv", index=False)

    daily, sched = battery_unit(prices, cal)
    annual = battery_annual(daily, cal)
    annual.to_csv(OUT_DIR / "battery_unit_annual.csv", index=False)
    daily.to_csv(OUT_DIR / "battery_unit_daily.csv", index=False)
    bsites = battery_sites(w, sites, annual, sched, "2024/25").merge(
        sites[["group", "region"]], left_on="site_code", right_index=True
    )
    bsites.to_csv(OUT_DIR / "battery_sites.csv", index=False)

    solar = solar_sites(w, cal, prices["wholesale"], sites, "2024/25")
    solar.to_csv(OUT_DIR / "solar_sites.csv", index=False)
    solar_summary = (
        solar.groupby(["group", "size"])[
            ["self_consumption", "demand_covered", "export_share", "value_gbp_kwp_year"]
        ]
        .median()
        .reset_index()
    )
    solar_summary.to_csv(OUT_DIR / "solar_summary.csv", index=False)

    fv, fv_days = forecast_value(w)
    fv.to_csv(OUT_DIR / "forecast_value.csv", index=False)
    fv_days.to_parquet(OUT_DIR / "forecast_value_site_days.parquet", index=False)
    mdf, msumm = monthly_billing_value()
    if not mdf.empty:
        mdf.to_csv(OUT_DIR / "monthly_billing_peaks.csv", index=False)

    b = bill[bill["fy"] == "2024/25"]
    ann = annual[annual["fy"] == "2024/25"].set_index("case")
    agile = ann[ann.index.str.startswith("Agile")]["value_gbp_kwh_year"]
    one = solar[solar["size"] == 1.0]
    summary = {
        "bill_2024_25": {
            "sites": int(len(b)),
            "gwh": round(float(b["mwh"].sum() / 1000.0), 1),
            "wholesale_cost_gbp_m": round(float(b["wholesale_cost_gbp"].sum() / 1e6), 2),
            "median_shape_premium_pct": round(float(b["shape_premium_pct"].median()), 2),
            "shape_premium_by_group": b.groupby("group")["shape_premium_pct"]
            .median()
            .round(2)
            .to_dict(),
            "median_red_share_energy": round(float(b["red_share_energy"].median()), 4),
            "red_share_time": round(float(b["red_share_time"].median()), 4),
            "red_gwh": round(float(b["red_mwh"].sum() / 1000.0), 2),
        },
        "battery_gbp_per_kwh_year_2024_25": {
            "wholesale": round(float(ann.loc["wholesale", "value_gbp_kwh_year"]), 1),
            **{
                f"red_{a:g}p": round(
                    float(ann.loc[f"wholesale + red {a:g}p", "value_gbp_kwh_year"]), 1
                )
                for a in RED_ADDERS
            },
            "agile_min": round(float(agile.min()), 1),
            "agile_max": round(float(agile.max()), 1),
            "cycles_per_day_wholesale": round(float(ann.loc["wholesale", "cycles"]), 2),
        },
        "battery_sites": {
            "sites": int(len(bsites)),
            "total_kwh": round(float(bsites["battery_kwh"].sum()), 0),
            "value_wholesale_gbp_year": round(float(bsites["value_wholesale_gbp_year"].sum()), 0),
            "value_red5_gbp_year": round(float(bsites["value_red5_gbp_year"].sum()), 0),
            "max_export_share_red5": round(float(bsites["export_share_red5"].max()), 4),
            "sites_exporting_over_1pct": int((bsites["export_share_red5"] > 0.01).sum()),
        },
        "solar_1kwp_per_kw_2024_25": {
            "sites": int(len(one)),
            "median_yield_kwh_kwp": round(float(one["yield_kwh_kwp"].median()), 0),
            "self_consumption_by_group": one.groupby("group")["self_consumption"]
            .median()
            .round(3)
            .to_dict(),
            "demand_covered_by_group": one.groupby("group")["demand_covered"]
            .median()
            .round(3)
            .to_dict(),
            "median_capture_ratio": round(float(one["capture_ratio"].median()), 3),
            "median_value_gbp_kwp_year": round(float(one["value_gbp_kwp_year"].median()), 1),
        },
        "forecast_value": fv.round(3).to_dict(orient="records"),
        "monthly_billing_peak_2024_26": msumm,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    logger.info("flexibility: %s", json.dumps(summary["battery_gbp_per_kwh_year_2024_25"]))
    return {"summary": summary}
