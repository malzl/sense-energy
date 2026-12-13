"""H3 Triads: do CHP sites import less in the Triad half-hour and from 16:00 to 19:00?

Hypothesis (stated before the test): sites with on-site generation run it, or shed load, at
the national winter peak to avoid transmission (Triad) charges. On Triad days their import in
the Triad half-hour and from 16:00 to 19:00 falls, against the same site's daytime import, more
than on ordinary winter weekdays; sites without CHP show no such dip (placebo).

Triads: NESO publications for 2022/23 to 2025/26 (11 inside the meter record; 2 December 2022
is before it). Dip index of a site-day: log mean import in the window minus log mean import
from 10:00 to 15:00 that day. Contrast for each site: Triad-day dip minus the mean dip on
ordinary weekdays (Monday to Friday, no bank holiday, not 24 Dec to 2 Jan, not a near-peak
day) within 21 days of the Triad. Group means of the site contrasts; CHP minus no CHP;
95% intervals from 3,999 draws of whole trusts. Values in % (100 x log difference).

Second confirmations: (a) near-peak days: the ten winter weekdays of each charging year with
the highest national demand peak that were not Triads (Triad warnings go out on such days,
so a site that avoids Triads should dip on them too); (b) the 2022/23 Triads, the last year
with the full demand residual charge, against the later ones; (c) the CHP sites that avoid the
red band in the earlier dispatch work.

Forecast check: are Triad days among the scored test dates of the Chronos-3 Large archive? If
not, the dense daily Chronos-2 archive of the special-day study (every test day, one day ahead)
gives the error in the window on Triad days against ordinary winter weekdays at the same sites.

Writes h3_triad_site_days.csv, h3_triad_contrasts.csv, h3_triad_forecast.csv and the
"h3_triads" block of summary.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    ROOT,
    STUDY,
    TRIADS,
    classification,
    daily_panel,
    ensure_out,
    local_clock,
    local_frame,
    trust_bootstrap,
    trust_of,
    update_summary,
)

from sense_energy.config import INTERIM_DIR  # noqa: E402

WINDOW_DAYS = 21
NEAR_PEAK = 10


def national_days() -> pd.DataFrame:
    """Daily national demand peak (MW) and its settlement period, winter weekdays."""
    nd = pd.read_parquet(
        INTERIM_DIR / "national_demand_halfhourly.parquet",
        columns=["datetime", "settlement_period", "nd"],
    )
    # settlement date = local date at the start of the period (mixed text formats in the file)
    nd["date"] = nd.datetime.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    idx = nd.groupby("date").nd.idxmax()
    peak = nd.loc[idx, ["date", "settlement_period", "nd"]].rename(
        columns={"settlement_period": "peak_sp", "nd": "peak_mw"}
    )
    return peak.reset_index(drop=True)


def charging_year(d: pd.Series) -> pd.Series:
    y = np.where(d.dt.month >= 11, d.dt.year, d.dt.year - 1)
    return pd.Series([f"{a}/{str(a + 1)[-2:]}" for a in y], index=d.index)


def day_classes(start, end) -> pd.DataFrame:
    from sense_energy.experiments.features import _holiday_set

    hol = set(pd.to_datetime(list(_holiday_set(range(2022, 2028)))))
    days = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    days = days[days.date.dt.month.isin([11, 12, 1, 2])]
    xmas = ((days.date.dt.month == 12) & (days.date.dt.day >= 24)) | (
        (days.date.dt.month == 1) & (days.date.dt.day <= 2)
    )
    days = days[(days.date.dt.dayofweek < 5) & ~days.date.isin(hol) & ~xmas].copy()
    days = days.merge(national_days(), on="date", how="left")
    days["year"] = charging_year(days.date)
    tri = TRIADS.set_index("date")
    days["triad"] = days.date.isin(tri.index)
    days["sp"] = days.date.map(tri.sp).fillna(days.peak_sp)
    rank = days[~days.triad].groupby("year").peak_mw.rank(ascending=False)
    days["near_peak"] = False
    days.loc[rank.index, "near_peak"] = rank <= NEAR_PEAK
    days["kind"] = np.select(
        [days.triad, days.near_peak], ["triad", "near-peak"], default="ordinary"
    )
    return days.reset_index(drop=True)


def dips(w: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """Dip indices for each site and classified day."""
    local = w.index  # naive local clock time
    date = local.normalize()
    hour = local.hour + local.minute / 60.0
    sp = local.hour * 2 + local.minute // 30 + 1  # settlement period, local clock
    keep = date.isin(days.date)
    w = w[keep]
    date, hour, sp = date[keep], hour[keep], sp[keep]
    spmap = days.set_index("date").sp
    sp_day = spmap.reindex(date).to_numpy()
    ref = (hour >= 10) & (hour < 15)
    eve = (hour >= 16) & (hour < 19)
    hh = sp == sp_day
    parts = []
    for name, m in (("ref", ref), ("eve", eve), ("sp", hh)):
        g = w[m].groupby(date[m]).mean()
        cnt = w[m].notna().groupby(date[m]).sum()
        need = {"ref": 9, "eve": 5, "sp": 1}[name]
        g = g.where(cnt >= need)
        parts.append(g.stack().rename(name))
    d = pd.concat(parts, axis=1).reset_index()
    d.columns = ["date", "site_code", "ref", "eve", "sp"]
    d = d[(d.ref > 0) & (d.eve > 0) & (d.sp > 0)]
    d["dip_eve"] = 100 * np.log(d.eve / d.ref)
    d["dip_sp"] = 100 * np.log(d.sp / d.ref)
    return d.merge(days[["date", "kind", "year"]], on="date")


def contrasts(d: pd.DataFrame, kind: str, years=None) -> pd.DataFrame:
    """For each site and day of ``kind``: dip minus mean dip on ordinary weekdays within 21 days;
    then the mean over those days for each site."""
    ords = d[d.kind == "ordinary"]
    target = d[d.kind == kind]
    if years is not None:
        target = target[target.year.isin(years)]
    rows = []
    for (site, day), r in target.set_index(["site_code", "date"]).iterrows():
        o = ords[(ords.site_code == site) & ((ords.date - day).abs().dt.days <= WINDOW_DAYS)]
        if len(o) < 5:
            continue
        rows.append(
            {
                "site_code": site,
                "date": day,
                "eve": r.dip_eve - o.dip_eve.mean(),
                "sp": r.dip_sp - o.dip_sp.mean(),
            }
        )
    c = pd.DataFrame(rows)
    return c


def group_stats(c: pd.DataFrame, chp: list[str], rb: list[str]) -> dict:
    s = c.groupby("site_code")[["eve", "sp"]].mean()
    s["trust"] = s.index.map(trust_of())
    s["chp"] = s.index.isin(chp)
    s["rb"] = s.index.isin(rb)
    out = {"sites_chp": int(s.chp.sum()), "sites_non": int((~s.chp).sum()), "days": None}
    out["days"] = int(c.date.nunique())
    for col in ("eve", "sp"):
        out[f"{col}_chp"] = trust_bootstrap(s, lambda f, c_=col: f.loc[f.chp, c_].mean())
        out[f"{col}_non"] = trust_bootstrap(s, lambda f, c_=col: f.loc[~f.chp, c_].mean())
        out[f"{col}_redband"] = trust_bootstrap(s, lambda f, c_=col: f.loc[f.rb, c_].mean())
        out[f"{col}_chp_minus_non"] = trust_bootstrap(
            s, lambda f, c_=col: f.loc[f.chp, c_].mean() - f.loc[~f.chp, c_].mean()
        )
        out[f"{col}_redband_minus_non"] = trust_bootstrap(
            s, lambda f, c_=col: f.loc[f.rb, c_].mean() - f.loc[~f.chp, c_].mean()
        )
    return out


def forecast_check(days: pd.DataFrame, chp: list[str]) -> tuple[dict, pd.DataFrame]:
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast"))
    from design import load, positions

    _, k, a = load("main")
    test = k[k.split.eq("test")].reset_index(drop=True)
    with np.load(STUDY / "chronos3/native/d01/large_c32768.npz") as z:
        scored = set(pd.to_datetime(test.iloc[z["row"]].day.unique()))
    tri = TRIADS[TRIADS.date >= "2025-06-01"]
    info = {
        "triads_in_test_period": [d.strftime("%Y-%m-%d") for d in tri.date],
        "triads_in_manifest": [
            d.strftime("%Y-%m-%d") for d in tri.date if d in set(pd.to_datetime(test.day))
        ],
        "triads_scored_large": [d.strftime("%Y-%m-%d") for d in tri.date if d in scored],
    }
    # dense daily Chronos-2 archive (every test day, one day ahead, 21 native levels)
    sd = STUDY / "special_days"
    iss = pd.read_parquet(sd / "daily_issues.parquet")
    q = np.load(sd / "daily_native.npy", mmap_mode="r")
    assert q.shape[0] == len(iss)
    wanted = days[(days.date >= "2025-06-01") & (days.date <= "2026-05-08")]
    m = iss.day.isin(wanted.date) & iss.eligible
    sub = iss[m].reset_index()
    pos, valid = positions(sub)
    y = a["y"][pos, sub.j.to_numpy()[:, None]]
    med = np.asarray(q[sub["index"].to_numpy()])[:, :, 10]
    clock = local_clock(pd.to_datetime(a["utc"][pos.ravel()], unit="ns", utc=True))
    hour = (clock.hour + clock.minute / 60.0).to_numpy().reshape(pos.shape)
    ok = valid & np.isfinite(y)
    eve = ok & (hour >= 16) & (hour < 19)
    sp = sub.day.map(days.set_index("date").sp).to_numpy()
    spn = (np.floor(hour * 2) + 1).astype(int)
    hh = ok & (spn == sp[:, None])
    rows = pd.DataFrame(
        {
            "site": sub.site,
            "day": sub.day,
            "y_eve": np.where(eve, y, 0).sum(1),
            "f_eve": np.where(eve, med, 0).sum(1),
            "y_sp": np.where(hh, y, 0).sum(1),
            "f_sp": np.where(hh, med, 0).sum(1),
            "n_eve": eve.sum(1),
        }
    )
    rows = rows[(rows.n_eve >= 5) & (rows.y_eve > 0) & (rows.y_sp > 0)]
    rows["err_eve"] = 100 * (rows.y_eve - rows.f_eve) / rows.y_eve
    rows["err_sp"] = 100 * (rows.y_sp - rows.f_sp) / rows.y_sp
    rows = rows.merge(
        wanted[["date", "kind"]].rename(columns={"date": "day"}), on="day", how="left"
    )
    rows["chp"] = rows.site.isin(chp)
    rows["trust"] = rows.site.map(trust_of())
    # contrast: Triad-day error minus ordinary-weekday error within 21 days, for each site
    out = []
    for (site, day), r in rows[rows.kind == "triad"].set_index(["site", "day"]).iterrows():
        o = rows[
            (rows.site == site)
            & (rows.kind == "ordinary")
            & ((rows.day - day).abs().dt.days <= WINDOW_DAYS)
        ]
        if len(o) < 5:
            continue
        out.append(
            {
                "site_code": site,
                "date": day,
                "eve": r.err_eve - o.err_eve.mean(),
                "sp": r.err_sp - o.err_sp.mean(),
                "chp": r.chp,
            }
        )
    c = pd.DataFrame(out)
    s = c.groupby("site_code")[["eve", "sp"]].mean()
    s["chp"] = s.index.isin(chp)
    s["trust"] = s.index.map(trust_of())
    info["dense_model"] = "Chronos-2, zero-shot, one day ahead, every test day"
    info["dense_triad_site_days"] = int(len(c))
    info["dense_chp_sites"] = int(s.chp.sum())
    for col in ("eve", "sp"):
        info[f"dense_{col}_chp"] = trust_bootstrap(s, lambda f, c_=col: f.loc[f.chp, c_].mean())
        info[f"dense_{col}_non"] = trust_bootstrap(s, lambda f, c_=col: f.loc[~f.chp, c_].mean())
        info[f"dense_{col}_chp_minus_non"] = trust_bootstrap(
            s, lambda f, c_=col: f.loc[f.chp, c_].mean() - f.loc[~f.chp, c_].mean()
        )
    return info, rows


def run() -> dict:
    out = ensure_out()
    df, chp, non = daily_panel()
    cl = classification()
    rb = sorted(cl.index[cl.red_band_avoiding])
    days = day_classes(df.date.min(), df.date.max())
    w = local_frame(chp + non)
    d = dips(w, days)
    d.to_csv(out / "h3_triad_site_days.csv", index=False)

    res = {}
    tables = []
    for label, kind, years in (
        ("triad_all", "triad", None),
        ("triad_2022_23", "triad", ["2022/23"]),
        ("triad_2023_on", "triad", ["2023/24", "2024/25", "2025/26"]),
        ("near_peak_all", "near-peak", None),
    ):
        c = contrasts(d, kind, years)
        c["contrast"] = label
        tables.append(c)
        res[label] = group_stats(c, chp, rb)
    pd.concat(tables).to_csv(out / "h3_triad_contrasts.csv", index=False)

    fc, frows = forecast_check(days, chp)
    frows.drop(columns="trust").to_csv(out / "h3_triad_forecast.csv", index=False)

    summary = {
        "triads_in_record": int(
            ((TRIADS.date >= df.date.min()) & (TRIADS.date <= df.date.max())).sum()
        ),
        "triads": [
            {"date": r.date.strftime("%Y-%m-%d"), "sp": int(r.sp), "mw": int(r.demand_mw)}
            for r in TRIADS.itertuples()
        ],
        "chp_sites": len(chp),
        "red_band_sites": len(rb),
        "non_chp_sites": len(non),
        "near_peak_days": int((days.kind == "near-peak").sum()),
        "ordinary_days": int((days.kind == "ordinary").sum()),
        **res,
        "forecast": fc,
    }
    update_summary("h3_triads", summary)
    for k_, v in res.items():
        print(k_, {kk: vv for kk, vv in v.items() if "minus" in kk or kk.endswith("chp")})
    print(fc)
    return summary


if __name__ == "__main__":
    run()
