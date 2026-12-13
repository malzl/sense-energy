"""H5 Embedded capacity register (NGED, November 2026, CC BY 4.0): on-site generation at our
sites in the NGED licence areas.

Hypothesis (stated before the test): the register lists the CHP plants that ERIC reports at
our NGED-area sites (agreement check), adds batteries, solar and standby sets that ERIC does
not show, and any connection dated inside the meter record (7 Dec 2022 to 8 May 2026) marks a
possible step in import.

Join, locally only: (1) exact import MPAN of our electricity meters against the register's
import MPAN; (2) site postcode against the register's postcode (spaces and case removed). Our
sites are in the NGED area when a meter's distributor id is 11, 14, 21 or 22. No name, address
or postcode leaves this machine or enters the outputs.

Types: CHP (cogeneration flag yes, or a gas engine or gas turbine), battery (stored energy),
solar, standby (oil-fired engines; gas engines without the CHP flag are counted under
"other fossil"), other.

Alternative join (second confirmation): any connected entry within 400 m of the site's
postcode centroid (eastings and northings in both files).

Step check for in-record connections: weekday-adjusted daily mean import 28 days after minus
28 days before the connection date, as a % of the before level, against the same difference
at the same calendar dates for all sites without CHP (placebo).

Writes h5_ecr_sites.csv (site_code, NGED flag, counts and capacity by type, first and last
connection date, ERIC CHP flag), h5_ecr_in_record.csv and the "h5_ecr" block of summary.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    EXTERNAL,
    INTERIM_DIR,
    classification,
    daily_panel,
    ensure_out,
    update_summary,
)

from sense_energy.config import GEO_DIR  # noqa: E402

ECR = EXTERNAL / "nged_ecr/raw_20261209/nged_ecr_nov_2026.csv"
NGED_IDS = {"11", "14", "21", "22"}
RECORD = (pd.Timestamp("2022-12-07"), pd.Timestamp("2026-05-08"))
NEAR_M = 400.0


def norm_pc(s: pd.Series) -> pd.Series:
    return s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def gen_type(r: pd.Series) -> str:
    src = str(r["energy_source_1"])
    tech = str(r["Energy Conversion Technology 1"])
    if str(r["chp_cogeneration(yes/no)"]).lower() == "yes":
        return "CHP"
    if src.startswith("Stored Energy") or tech.startswith("Storage"):
        return "battery"
    if src == "Solar":
        return "solar"
    if src == "Fossil - Oil":
        return "standby"
    if src == "Fossil - Gas" and (tech.startswith("Engine") or "turbine" in tech.lower()):
        return "CHP"
    if src.startswith("Fossil"):
        return "other fossil"
    if src == "data not available":
        return "unknown"
    return "other"


def load_ecr() -> pd.DataFrame:
    d = pd.read_csv(ECR, low_memory=False, dtype=str)
    d["pc"] = norm_pc(d["postcode"])
    d["mpan"] = d["import_mpan/msid"].astype(str).str.strip()
    d["type"] = d.apply(gen_type, axis=1)
    d["mw"] = pd.to_numeric(d["already_connected_registered_capacity(mw)"], errors="coerce")
    d["connected"] = pd.to_datetime(d["date_connected"], format="%d/%m/%Y", errors="coerce")
    d["e"] = pd.to_numeric(
        d["location(x-coordinate):_eastings_(where_data_is_held)"], errors="coerce"
    )
    d["n"] = pd.to_numeric(
        d["location(y-coordinate):_northings_(where_data_is_held)"], errors="coerce"
    )
    keep = ["pc", "mpan", "type", "mw", "connected", "connection_status", "e", "n"]
    return d[keep].reset_index(names="ecr_row")


def our_sites() -> pd.DataFrame:
    s = pd.read_parquet(INTERIM_DIR / "sites.parquet").drop_duplicates("site_code")
    m = pd.read_parquet(
        INTERIM_DIR / "consumption_halfhourly.parquet", columns=["mpxn", "site_code", "energy_type"]
    ).drop_duplicates()
    m = m[m.energy_type == "elec"].copy()
    m["mpan"] = m.mpxn.astype(str)
    m["nged"] = m.mpan.str[:2].isin(NGED_IDS)
    nged = m.groupby("site_code").nged.any()
    s = s[s.site_code.isin(m.site_code)].copy()
    s["pc"] = norm_pc(s.postcode)
    s["nged"] = s.site_code.map(nged).fillna(False)
    eric = {}
    for y in ("2023_24", "2024_25", "2025_26"):
        e = pd.read_parquet(INTERIM_DIR / f"eric_{y}_site.parquet").drop_duplicates("site_code")
        eric[y] = e.set_index("site_code").chp_units.reindex(s.site_code).fillna(0).to_numpy() > 0
    s["eric_chp_any"] = np.logical_or.reduce(list(eric.values()))
    s["eric_chp_2024_25"] = eric["2024_25"]
    return s[["site_code", "pc", "nged", "eric_chp_any", "eric_chp_2024_25"]], m


def step_at(daily: pd.DataFrame, site: str, date: pd.Timestamp, non: list[str]) -> dict:
    def change(sub):
        before = sub[(sub.date < date) & (sub.date >= date - pd.Timedelta(days=28))]
        after = sub[(sub.date >= date) & (sub.date < date + pd.Timedelta(days=28))]
        if len(before) < 14 or len(after) < 14:
            return np.nan
        return 100 * (after.kw_adj.mean() / before.kw_adj.mean() - 1)

    own = change(daily[daily.site_code == site])
    placebo = [change(daily[daily.site_code == s]) for s in non]
    placebo = np.array([p for p in placebo if np.isfinite(p)])
    return {
        "change_pct": own,
        "placebo_mean_pct": float(placebo.mean()) if len(placebo) else np.nan,
        "placebo_q025": float(np.quantile(placebo, 0.025)) if len(placebo) else np.nan,
        "placebo_q975": float(np.quantile(placebo, 0.975)) if len(placebo) else np.nan,
    }


def run() -> dict:
    out = ensure_out()
    ecr = load_ecr()
    sites, meters = our_sites()
    by_mpan = meters[["site_code", "mpan"]].merge(ecr, on="mpan", how="inner")
    by_mpan["how"] = "MPAN"
    by_pc = sites[["site_code", "pc"]].merge(ecr, on="pc", how="inner")
    by_pc["how"] = "postcode"
    hits = pd.concat([by_mpan, by_pc], ignore_index=True)
    hits = hits.sort_values("how").drop_duplicates(["site_code", "ecr_row"], keep="first")
    hits = hits[hits.connection_status.str.lower() == "connected"]

    types = ["CHP", "battery", "solar", "standby", "other fossil", "other", "unknown"]

    # alternative join: any connected entry within NEAR_M metres of the site's postcode centroid
    geo = pd.read_parquet(GEO_DIR / "sites_geo.parquet").set_index("site_code")
    ng_sites = sites[sites.nged].site_code
    xy = geo.reindex(ng_sites)[["eastings", "northings"]].dropna()
    conn = ecr[(ecr.connection_status.str.lower() == "connected") & ecr.e.notna()]
    near = []
    for site, (ee, nn) in xy.iterrows():
        dist = np.hypot(conn.e - ee, conn.n - nn)
        for r in conn[dist <= NEAR_M].itertuples():
            near.append({"site_code": site, "type": r.type, "mw": r.mw, "connected": r.connected})
    near = pd.DataFrame(near, columns=["site_code", "type", "mw", "connected"])
    ncnt = near.pivot_table(index="site_code", columns="type", values="mw", aggfunc="count")
    ncnt = ncnt.reindex(columns=types).fillna(0).astype(int).add_prefix("near_n_")
    cnt = hits.pivot_table(index="site_code", columns="type", values="ecr_row", aggfunc="count")
    mw = hits.pivot_table(index="site_code", columns="type", values="mw", aggfunc="sum")
    cnt = cnt.reindex(columns=types).fillna(0).astype(int).add_prefix("n_")
    mw = mw.reindex(columns=types).fillna(0).add_prefix("mw_")
    first = hits.groupby("site_code").connected.min().rename("first_connected")
    last = hits.groupby("site_code").connected.max().rename("last_connected")
    via = hits.groupby("site_code").how.agg(lambda v: "+".join(sorted(set(v)))).rename("matched_by")
    tab = sites.set_index("site_code")[["nged", "eric_chp_any", "eric_chp_2024_25"]]
    cl = classification()
    tab["chp_group"] = tab.index.isin(cl.index)
    tab = tab.join([cnt, mw, first, last, via, ncnt])
    for c in [*cnt.columns, *ncnt.columns]:
        tab[c] = tab[c].fillna(0).astype(int)
    tab["listed"] = tab.matched_by.notna()
    analysed = set(
        pd.read_csv(
            out.parents[1] / "hospital_forecast/main/site_factors/sites.csv", usecols=["site_code"]
        ).site_code
    )
    tab["analysed"] = tab.index.isin(analysed)
    tab.to_csv(out / "h5_ecr_sites.csv")

    ng = tab[tab.nged]
    ng_a = ng[ng.analysed]
    agree = pd.crosstab(ng_a.eric_chp_any, ng_a.n_CHP > 0)

    # in-record connections as possible steps
    df, chp, non = daily_panel()
    from h2_chp_steps import adjusted

    daily = adjusted(df)
    inrec = hits[hits.connected.between(*RECORD) & hits.site_code.isin(daily.site_code)]
    rows = []
    for r in inrec.itertuples():
        rows.append(
            {
                "site_code": r.site_code,
                "type": r.type,
                "mw": r.mw,
                "connected": r.connected,
                **step_at(daily, r.site_code, r.connected, non),
            }
        )
    inr = pd.DataFrame(rows)
    inr.to_csv(out / "h5_ecr_in_record.csv", index=False)

    summary = {
        "register_rows": int(len(ecr)),
        "our_sites_with_meters": int(len(tab)),
        "nged_sites": int(tab.nged.sum()),
        "nged_sites_analysed": int(len(ng_a)),
        "nged_sites_listed": int(ng.listed.sum()),
        "nged_sites_analysed_listed": int(ng_a.listed.sum()),
        "matched_by_mpan_sites": int(tab.matched_by.fillna("").str.contains("MPAN").sum()),
        "listed_outside_nged": int((tab.listed & ~tab.nged).sum()),
        "counts_sites_with": {t: int((ng[f"n_{t}"] > 0).sum()) for t in types},
        "capacity_mw": {t: float(ng[f"mw_{t}"].sum()) for t in types},
        "eric_chp_nged_analysed": int(ng_a.eric_chp_any.sum()),
        "ecr_chp_nged_analysed": int((ng_a.n_CHP > 0).sum()),
        "agree_table": {str(k): v for k, v in agree.to_dict().items()},
        "near_m": NEAR_M,
        "near_sites_with": {t: int((ng[f"near_n_{t}"] > 0).sum()) for t in types},
        "near_chp_at_eric_chp_sites": int((ng_a.eric_chp_any & (ng_a.near_n_CHP > 0)).sum()),
        "near_chp_at_non_eric_sites": int((~ng_a.eric_chp_any & (ng_a.near_n_CHP > 0)).sum()),
        "exact_or_near_chp_at_eric_chp_sites": int(
            (ng_a.eric_chp_any & ((ng_a.near_n_CHP > 0) | (ng_a.n_CHP > 0))).sum()
        ),
        "near_in_record": int(near.connected.between(*RECORD).sum()),
        "near_in_record_types": near[near.connected.between(*RECORD)].type.value_counts().to_dict(),
        "chp_group_nged": int(ng.chp_group.sum()),
        "chp_group_nged_listed_chp": int((ng.chp_group & (ng.n_CHP > 0)).sum()),
        "connections_in_record": int(len(inr)),
        "in_record_types": inr.type.value_counts().to_dict() if len(inr) else {},
        "in_record_outside_placebo_band": int(
            ((inr.change_pct < inr.placebo_q025) | (inr.change_pct > inr.placebo_q975)).sum()
        )
        if len(inr)
        else 0,
    }
    update_summary("h5_ecr", summary)
    print(pd.Series(summary).to_string())
    print(inr.to_string())
    return summary


if __name__ == "__main__":
    run()
