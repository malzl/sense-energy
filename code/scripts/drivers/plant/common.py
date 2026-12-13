"""Shared data and statistics for the plant-and-tariffs driver thread.

Sources read here (downloads sit untouched in their own directories under code/data/external):

- National Gas System Average Price (SAP, data item PUBOB603, p/kWh by gas day):
  national_gas_sap/raw_20261209/sap_YYYY.csv
- NESO Triad publications (PDF, one for each charging year, read once into TRIADS below):
  neso_triads/raw_20261209/triads_YYYY_YY_doc*.pdf
- NGED embedded capacity register, November 2026 (CC BY 4.0): nged_ecr/raw_20261209/

Site groups follow the earlier CHP dispatch work (results/experiments/chp_dispatch): the
23 sites with on-site CHP, their heat-led, price-following and red-band-avoiding flags, and the
clean sample of sites without CHP (``heat_drivers.subset``) as the placebo.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sense_energy.config import INTERIM_DIR, PROJECT_ROOT  # noqa: E402

ROOT = PROJECT_ROOT
EXTERNAL = ROOT / "code/data/external"
OUT = ROOT / "results/experiments/drivers/plant"
DISPATCH = ROOT / "results/experiments/chp_dispatch"
CHP_GEN = ROOT / "results/experiments/chp/generation_2024_25.csv"
STUDY = ROOT / "results/experiments/hospital_forecast/main"
TZ = "Europe/London"
DRAWS = 3999
SEED = 20261209

# NESO "Triads 20YY/YY" publications: date, settlement period (1 = 00:00-00:30 local clock
# time), net system demand (MW). 2 December 2022 lies before the meter record (7 Dec 2022).
TRIADS = pd.DataFrame(
    [
        ("2022-12-02", 36, 39573, "2022/23"),
        ("2022-12-15", 35, 44561, "2022/23"),
        ("2023-01-17", 35, 42022, "2022/23"),
        ("2023-12-05", 35, 42400, "2023/24"),
        ("2024-01-04", 35, 39530, "2023/24"),
        ("2024-01-17", 36, 43984, "2023/24"),
        ("2024-11-20", 37, 42038, "2024/25"),
        ("2025-01-09", 36, 44245, "2024/25"),
        ("2025-02-10", 36, 41975, "2024/25"),
        ("2025-11-20", 34, 40976, "2025/26"),
        ("2026-01-05", 35, 45004, "2025/26"),
        ("2026-02-03", 37, 41227, "2025/26"),
    ],
    columns=["date", "sp", "demand_mw", "year"],
).assign(date=lambda d: pd.to_datetime(d.date))


def ensure_out() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def update_summary(key: str, payload: dict) -> None:
    """Merge one hypothesis block into summary.json."""
    path = ensure_out() / "summary.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = payload
    path.write_text(json.dumps(data, indent=2, default=_jsonable) + "\n")


def _jsonable(x):
    if isinstance(x, np.integer | np.bool_):
        return x.item()
    if isinstance(x, np.floating):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    raise TypeError(type(x))


# --------------------------------------------------------------------------------------------
# Prices
# --------------------------------------------------------------------------------------------


def sap_daily() -> pd.DataFrame:
    """System Average Price of gas for each gas day, p/kWh and GBP/MWh."""
    parts = []
    for path in sorted((EXTERNAL / "national_gas_sap/raw_20261209").glob("sap_*.csv")):
        d = pd.read_csv(path)
        parts.append(d[["Applicable For", "Value"]])
    d = pd.concat(parts)
    d["date"] = pd.to_datetime(d["Applicable For"], format="%d/%m/%Y")
    d = d.groupby("date", as_index=False)["Value"].mean().rename(columns={"Value": "sap_p_kwh"})
    d["gas_gbp_mwh"] = 10.0 * d["sap_p_kwh"]
    return d


def power_hourly() -> pd.DataFrame:
    """Elexon market index price by local date and hour (the traded provider only)."""
    from sense_energy.data.prices import load_mid

    p = load_mid()
    local = p["datetime"].dt.tz_convert(TZ)
    p["date"] = local.dt.normalize().dt.tz_localize(None)
    p["hour"] = local.dt.hour
    return p.groupby(["date", "hour"], as_index=False)["price_gbp_mwh"].mean()


def spark_daily(efficiency: float = 0.35) -> pd.DataFrame:
    """Daily mean power price, gas price and spark spread (GBP/MWh of electricity)."""
    p = power_hourly()
    day = p.groupby("date", as_index=False)["price_gbp_mwh"].mean()
    peak = (
        p[p.hour.between(7, 18)]
        .groupby("date", as_index=False)["price_gbp_mwh"]
        .mean()
        .rename(columns={"price_gbp_mwh": "power_day_gbp_mwh"})
    )
    d = day.merge(peak, on="date").merge(sap_daily(), on="date", how="inner")
    d = d.rename(columns={"price_gbp_mwh": "power_gbp_mwh"})
    d["spark_gbp_mwh"] = d.power_gbp_mwh - d.gas_gbp_mwh / efficiency
    return d


# --------------------------------------------------------------------------------------------
# Sites
# --------------------------------------------------------------------------------------------


def sites() -> pd.DataFrame:
    return pd.read_parquet(INTERIM_DIR / "sites.parquet").drop_duplicates("site_code")


def trust_of() -> pd.Series:
    return sites().set_index("site_code")["organisation_name"]


USE_LOCAL_CLOCK_FLAGS = True


def classification() -> pd.DataFrame:
    """The 23 CHP sites of the earlier dispatch work with their flags and 2024/25 CHP size."""
    cl = pd.read_csv(DISPATCH / "classification.csv").set_index("site_code")
    fixed = OUT / "dispatch_local_clock.csv"
    if USE_LOCAL_CLOCK_FLAGS and fixed.exists():
        # flags re-estimated with the meter stamps read as local clock time
        # (reclassify_local_clock.py): two sites leave the red-band group, one joins the
        # price-following group
        f = pd.read_csv(fixed).set_index("site_code")
        for c in ("price_following", "red_band_avoiding", "red_band_vs_no_chp_pct"):
            cl[c] = f[f"{c}_local_clock"].reindex(cl.index)
    keep = [
        "heat_led",
        "price_following",
        "red_band_avoiding",
        "red_band_vs_no_chp_pct",
        "chp_elec_kw",
        "capacity_factor",
        "chp_share",
        "plausible",
    ]
    return cl[keep]


def daily_panel() -> tuple[pd.DataFrame, list[str], list[str]]:
    """The daily site panel of weather_causal with the CHP sites and the clean non-CHP sample."""
    from sense_energy.analysis import heat_drivers as hd
    from sense_energy.analysis import weather_causal as wc

    df = wc.panel()
    chp = sorted(df.loc[df["group"] == "on-site CHP", "site_code"].unique())
    non = sorted(hd.subset(df)["site_code"].unique())
    df = df[df.site_code.isin(chp + non)].reset_index(drop=True)
    df["is_chp"] = df.site_code.isin(chp).astype(float)
    df["trust"] = df.site_code.map(trust_of())
    return df, chp, non


# The meter stamps are local wall-clock time stored with a UTC label (interpolated readings sit
# in the missing spring-forward hour; site profiles do not move at the clock changes; see
# code/scripts/drivers/rhythm/common.py). Read them as local time: drop the label, do not
# convert. Elexon and NESO times are true UTC and are converted to local time.
STORED_IS_LOCAL = True


def local_clock(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive local wall-clock times of stored meter stamps."""
    index = pd.DatetimeIndex(index)
    if STORED_IS_LOCAL:
        return index.tz_localize(None) if index.tz is not None else index
    return index.tz_convert(TZ).tz_localize(None)


def local_frame(sites_: list[str] | None = None) -> pd.DataFrame:
    """Half-hourly import (kW) of the processed wide panel, naive local clock time."""
    w = pd.read_parquet(ROOT / "code/data/processed/elec/site/wide_raw.parquet")
    if sites_ is not None:
        w = w[[s for s in sites_ if s in w.columns]]
    w = w * 2.0
    w.index = local_clock(w.index)
    return w


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------


def trust_bootstrap(frame: pd.DataFrame, stat, draws: int = DRAWS, seed: int = SEED):
    """Resample whole trusts (column ``trust``) ``draws`` times; return the point estimate and
    the 2.5 and 97.5 percentiles of ``stat(frame)``. Draws where the statistic is undefined
    are skipped and counted."""
    rng = np.random.default_rng(seed)
    trusts = frame["trust"].to_numpy()
    codes, inv = np.unique(trusts, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(codes))]
    point = stat(frame)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(codes), len(codes))
        idx = np.concatenate([members[k] for k in pick])
        v = stat(frame.iloc[idx])
        if np.isfinite(v):
            out.append(v)
    out = np.asarray(out)
    lo, hi = np.quantile(out, [0.025, 0.975]) if len(out) else (np.nan, np.nan)
    return float(point), float(lo), float(hi), int(draws - len(out))


def date_block_bootstrap(
    frame: pd.DataFrame, stat, block_days: int = 14, draws: int = DRAWS, seed: int = SEED
):
    """Resample 14-day date blocks (column ``day``) jointly across sites."""
    rng = np.random.default_rng(seed)
    day = pd.to_datetime(frame["day"])
    block = ((day - day.min()).dt.days // block_days).to_numpy()
    codes, inv = np.unique(block, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(codes))]
    point = stat(frame)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(codes), len(codes))
        idx = np.concatenate([members[k] for k in pick])
        v = stat(frame.iloc[idx])
        if np.isfinite(v):
            out.append(v)
    out = np.asarray(out)
    lo, hi = np.quantile(out, [0.025, 0.975])
    return float(point), float(lo), float(hi), int(draws - len(out))


# --------------------------------------------------------------------------------------------
# Forecast archive (Chronos-3 Large, native quantiles, scheduled test rows)
# --------------------------------------------------------------------------------------------


def native_errors(lead: int) -> pd.DataFrame:
    """One row for each scored half-hour of the native Chronos-3 Large archive (683 days of
    history) at ``lead`` days: site, day, local clock hour (stored stamps read as local time),
    reading y and median forecast (kWh in the half-hour). ``day`` is the panel's target day;
    in summer time it runs from 23:00 to 23:00 local time (design.py converts the stamps). Error convention: y minus median; above zero, the forecast was too low."""
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
    from design import load, positions

    _, k, a = load("main")
    test = k[k.split.eq("test")].reset_index(drop=True)
    path = STUDY / f"chronos3/native/d{lead:02d}/large_c32768.npz"
    with np.load(path) as z:
        rows = z["row"]
        levels = z["levels"]
        q = z["forecast"]
    mid = int(np.argmin(np.abs(levels - 0.5)))
    lo10 = int(np.argmin(np.abs(levels - 0.1)))
    hi90 = int(np.argmin(np.abs(levels - 0.9)))
    t = test.iloc[rows].reset_index(drop=True)
    pos, valid = positions(t)
    y = a["y"][pos, t.j.to_numpy()[:, None]]
    clock = local_clock(pd.to_datetime(a["utc"][pos.ravel()], unit="ns", utc=True))
    hour = (clock.hour + clock.minute / 60.0).to_numpy().reshape(pos.shape)
    ok = valid & np.isfinite(y)
    r, c = np.nonzero(ok)
    return pd.DataFrame(
        {
            "row": rows[r],
            "site": t.site.to_numpy()[r],
            "day": t.day.to_numpy()[r],
            "slot": c,
            "hour": hour[r, c],
            "y": y[r, c].astype(float),
            "med": q[r, c, mid].astype(float),
            "q10": q[r, c, lo10].astype(float),
            "q90": q[r, c, hi90].astype(float),
            "lead": lead,
        }
    )
