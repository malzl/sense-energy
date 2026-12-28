"""Site and trust matrices of the NHS Estates Returns (ERIC) with KH03 beds, for the search for clusters.

Sites: clinical sites with a floor area; administration and stores among the non-inpatient sites are left out.
Every variable is a ratio to the floor area, a share, or an indicator. Floor area itself enters once. Skewed ratios are
logs with an offset (5th percentile of the positive values), so a reported zero stays below every positive value.
"Not Applicable" counts as zero where the site type makes it zero (meals, beds, laundry, porters at sites without
inpatients) and as missing elsewhere (energy, water, waste and backlog of sites that a landlord services).
Outcomes (electricity, heat, overheating, failures) are never among the variables of BLOCKS["estate"].

    from matrix import sites, trusts, BLOCKS
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "code/src"), str(ROOT / "code/scripts/hospital_weather_profiles")]
from sense_energy.data import eric  # noqa: E402

INTERIM = ROOT / "code/data/interim"
OUT = ROOT / "results/experiments/clinical_review/profiles/scenarios/clusters"
PRIV = ROOT / "results/experiments/clinical_review/profiles/scenarios/private"
YEARS = ("2025_26", "2024_25")
TYPES = {
    "General acute hospital": "acute",
    "Mixed service hospital": "acute",
    "Specialist hospital (acute only)": "acute",
    "Community hospital (with inpatient beds)": "community",
    "Other inpatient": "community",
    "Mental Health (including Specialist services)": "mental health",
    "Mental Health and Learning Disabilities": "mental health",
    "Learning Disabilities": "mental health",
    "Non inpatient": "non-inpatient",
}
# The three groups of the paper: acute hospitals, other inpatient sites, other clinical sites.
GROUP = {"acute": 0, "community": 1, "mental health": 1, "non-inpatient": 2}
LOG, SHARE, FLAG = {}, {}, {}  # filled below: name -> function(numeric columns, raw)
FAILURE = ("Electrical systems", "Power failure")
# More than 10% of sites report the same ratio (three digits) as two or more other sites of their trust, in at least one
# year: the trust spreads a total, or a standard ceiling height, over its floor area. Left out of every site matrix.
SPREAD = [
    "volume per m2",
    "management cost",
    "medical equipment cost",
    "other soft FM cost",
    "grounds cost",
]


def raw(year):
    y = eric.YEARS[year]
    d = pd.read_csv(
        eric._path("site", year),
        low_memory=False,
        encoding=y["encoding"],
        header=y.get("header", 0),
    )
    return eric.normalise_columns(d)


def build(year):
    """One row per clinical site: identifiers, outcomes (o_), estate variables (e_), energy variables (n_)."""
    r = raw(year)
    r = r[r["Site Type"].isin(TYPES)]
    r = r[~r["Non Inpatient Type"].isin(["Administration", "Warehouse/Store"])].reset_index(
        drop=True
    )
    food = "Inpatient food ingredients"
    r = r.rename(columns={c: food for c in r if c.startswith(food)})
    x = lambda c: eric._num(r[c])  # noqa: E731
    z = lambda c: x(c).fillna(0)  # noqa: E731
    total = lambda *c: sum(z(k) for k in c)  # noqa: E731
    g = x("Gross internal floor area (m²)").where(lambda v: v > 0)
    d = pd.DataFrame(
        dict(
            site=r["Site Code"].str.strip(),
            trust=r["Trust Code"].str.strip(),
            region=r["Commissioning Region"].str.replace(" COMMISSIONING REGION", ""),
            type=r["Site Type"].map(TYPES),
            type9=r["Site Type"],
            trust_type=r["Trust Type"],
            gia=g,
        )
    )
    d["group"] = d["type"].map(GROUP)
    bed = d["type"].ne("non-inpatient")
    at = {}  # log ratios
    at["volume per m2"] = x("Site heated volume (m³)") / g
    at["floor area per building"] = g / x("Buildings on site (No.)").clip(1)
    at["finance cost"] = (
        total(
            "Depreciation (£)", "Public Dividend Capital (PDC) (£)", "Interest on Capital (£)",
            "Leases and rent (£)", "Other Estates and Facilities finance costs (£)",
        ) / g
    )  # fmt: skip
    at["maintenance cost"] = (
        x("Estates and property maintenance (£)") + z("Other Hard FM (Estates) costs (£)")
    ) / g
    at["other soft FM cost"] = x("Other Soft FM (Hotel Services) costs (£)") / g
    at["management cost"] = x("Management (Hard and Soft FM) costs (£)") / g
    at["medical equipment cost"] = x("Electro Bio Medical Equipment maintenance (£)") / g
    at["grounds cost"] = x("Grounds and gardens maintenance (£)") / g
    risk = "Cost to eradicate {} risk backlog (£)"
    at["severe backlog"] = (x(risk.format("high")) + x(risk.format("significant"))) / g
    at["lesser backlog"] = (x(risk.format("moderate")) + x(risk.format("low"))) / g
    inv = "Investment to reduce backlog maintenance - {} Infrastructure Risk (£)"
    at["backlog investment"] = (x(inv.format("Critical")) + x(inv.format("non Critical"))) / g
    room = "Single bedrooms for patients {} en-suite facilities (No.)"
    single, plain = z(room.format("with")), z(room.format("without"))
    at["single rooms"] = (single + plain) / g
    at["isolation rooms"] = z("Isolation rooms (No.)") / g
    at["inpatient meals"] = z("Inpatient main meals requested (No.)") / g
    at["food cost per meal"] = (
        z("Inpatient food service cost (£)") / z("Inpatient main meals requested (No.)").where(lambda v: v > 0)
    ).fillna(0)  # fmt: skip
    at["laundry"] = z("Laundered pieces per annum (No.)") / g
    at["porters"] = z("Portering staff (WTE)") / g
    at["catering staff"] = z("Catering staff (WTE)") / g
    clinical = x("Incineration (clinical waste) weight (Tonnes)") + x(
        "Alternative Treatment (clinical waste) weight (Tonnes)"
    )
    at["clinical waste"] = clinical / g
    at["offensive waste"] = x("Offensive waste weight (Tonnes)") / g
    dom = "Domestic waste ({}) weight (Tonnes)"
    recycled, burnt, land = (x(dom.format(k)) for k in ("recycling", "incineration", "landfill"))
    domestic = recycled + burnt + land + z(dom.format("food"))
    at["domestic waste"] = domestic / g
    at["food waste"] = z(dom.format("food")) / g
    at["confidential waste"] = x("Confidential waste weight (Tonnes)") / g
    at["water"] = x("Water volume (including borehole) (m³)") / g
    at["cleaning cost"] = x("Cleaning service cost (£)") / g
    at["cleaning staff"] = x("Cleaning staff (WTE)") / g
    at["parking spaces"] = z("Parking spaces available (No.)") / g
    at["land"] = z("Land area owned (Hectares)") / g
    share = {}
    share["pathology, sterile and private space"] = (
        z("Pathology (m²)") + z("Clinical Sterile Services Dept. (CSSD) (m²)") + z("Private patient (m²)")
    ) / g  # fmt: skip
    share["other clinical space"] = x("Clinical space - other (m²)") / g
    share["office space"] = (
        total(
            "Medical records (m²)", "Human Resources (m²)", "Information Technology (m²)",
            "General Administration (m²)",
        ) / g
    )  # fmt: skip
    share["restaurant and retail space"] = (
        z("Restaurants and cafés (m²)") + z("Retail sales area - Commercial (m²)")
    ) / g
    share["staff accommodation"] = z("Staff Accommodation (m²)") / g
    share["not functionally suitable"] = (
        x("Not functionally suitable - occupied floor area (m²)") / g
    )
    share["empty or under-used"] = (
        x("Floor area - empty (m²)") + x("Floor area - under used (m²)")
    ) / g
    share["unoccupied by the trust"] = 1 - x("Occupied floor area (m²)") / g
    share["en-suite share of single rooms"] = (
        single / (single + plain).where(lambda v: v > 0)
    ).fillna(0)
    share["recycling share"] = recycled / domestic.where(domestic > 0)
    share["digital meal orders"] = (
        z("Inpatient meals ordered with a digital or electronic meal ordering system (%)") / 100
    )
    age = pd.concat([x(c).rename(c) for c in eric.AGE_BANDS if c in r], axis=1)
    whole = age.sum(axis=1).where(lambda v: v > 0)
    share["built before 1948"] = age["Age profile - pre 1948 (%)"] / whole
    share["built since 2005"] = (
        age[[c for c in age if any(k in c for k in ("2005", "2015", "2025"))]].sum(axis=1) / whole
    )
    p = age.div(whole, axis=0)
    share["mixture of building ages"] = 1 - (p**2).sum(axis=1).where(whole.notna())
    flag = {}
    ten = r["Tenure"].fillna("")
    flag["PFI or LIFT"] = ten.str.contains("PFI|LIFT")
    flag["leased"] = ten.str.contains("ease") & ~flag["PFI or LIFT"]
    flag["cleaning outsourced"] = r["Cleaning service provision (Select)"].eq("Outsourced")
    flag["kitchen on site"] = r["Inpatient meal preparation (Select)"].str.startswith(
        "On-site", na=False
    )
    flag["laundry on site"] = r["Onsite laundry (Select)"].eq("Yes")
    flag["paid parking"] = z("Average fee charged per hour for patient/visitor parking (£)") > 0
    plan = r["Heat decarbonisation plan (Select)"]
    e = {"floor area": np.log(g), "mean building year": eric.mean_build_year(r).clip(1900)}
    e |= {k: log(v) for k, v in at.items()} | {k: v.clip(0, 1) for k, v in share.items()}
    e |= {k: v.astype(float) for k, v in flag.items()}
    # Energy: electricity includes CHP output and excludes exports.
    supply = pd.concat([x(c) for c in eric.ELEC_COMPONENTS], axis=1).sum(axis=1, min_count=1)
    chp = z("Electrical energy output of CHP system/s (kWh)")
    use = supply + chp - z("Exported electricity (kWh)")
    fuel = x("Gas consumed (kWh)") + z("Oil consumed (kWh)")
    burn = z("Fossil energy (Gas) input to CHP system/s (kWh)") + z(
        "Fossil energy (Other) input to CHP system/s (kWh)"
    )
    heat = fuel + total("Steam consumed (kWh)", "Hot water consumed (kWh)") - np.minimum(burn, fuel)
    heat = heat + z("Thermal energy output of CHP system/s (kWh)")
    solar = z("Electricity - trust owned solar consumed (kWh)") + z(
        "Electricity - third party owned solar consumed (kWh)"
    )
    old = z(
        "Number of primary heating gas boilers older than 10 years (100kW and above) (No.)"
    ) + z("Number of primary heating gas boilers older than 10 years (less than 100kW) (No.)")
    kva, peak = x("Available electrical capacity (kVA)"), x("Maximum electrical demand (kW)")
    n = {
        "electricity": log(use.where(use > 0) / g),
        "heat": log(heat.where(supply > 0) / g),
        "LED share": (x("LED lighting coverage (%)") / 100).clip(0, 1),
        "heat pumps": z("Heat pumps installed on site (No.)").gt(0).astype(float),
        "solar": solar.gt(0).astype(float),
        "CHP": chp.gt(0).astype(float),
        "old boilers": log(old / g),
        "electrical capacity": log(kva.where(kva > 0) / g),
        "electric vehicle charging": z("Electric vehicle charging points (No.)")
        .gt(0)
        .astype(float),
        "heat decarbonisation plan": plan.eq("Yes").astype(float),
        "green tariff": x("Electricity - green electricity consumed (kWh)").gt(0).astype(float),
    }
    kinds = [c for c in r if c.endswith("clinically impactful - Incident type (Select)")]
    o = {
        "elec": (use / g).where((use / g).between(10, 500)),
        "heat": (heat / g).where((heat / g).between(10, 1500)),
        "overheating": x("Overheating occurrences triggering a risk assessment (No.)"),
        "electrical": r[kinds].isin(FAILURE).any(axis=1).astype(float),
        "incidents": total(
            "Estates and facilities related incidents related to Critical Infrastructure Risk (No.)",
            "Estates and facilities related incidents related to Non-Critical Infrastructure Risk (No)",
            "Estates and facilities incidents related - other (No)",
        ),
        "flood": z("Flood occurrences triggering a risk assessment (No)"),
        "headroom": (peak / kva).where((peak > 0) & (kva > 0) & (peak < 3 * kva)),
        "supply": supply,
        "chp": chp,
    }
    d = pd.concat(
        [d, *(pd.DataFrame(v).add_prefix(k) for k, v in (("e_", e), ("n_", n), ("o_", o)))], axis=1
    )
    ratio = pd.DataFrame({**at, "electricity": use / g, "heat": heat / g})
    d["beds_site"] = bed
    d = d[d.gia.notna()]
    return d.reset_index(drop=True), ratio.loc[d.index].reset_index(drop=True)


def log(v):
    v = v.astype(float).where(lambda q: q >= 0)
    return np.log(v + np.nanpercentile(v[v > 0], 5))


def positions(d):
    p = pd.concat(
        [
            pd.read_parquet(INTERIM / f"eric_{y}_site.parquet", columns=["site_code", "latitude", "longitude"])
            for y in ("2025_26", "2024_25", "2023_24")
        ]
    ).dropna().drop_duplicates("site_code").set_index("site_code")  # fmt: skip
    return d.join(p, on="site")


def sites(year, blocks=("e_",), complete=0.2, groups=None):
    """Matrix for clustering: identifiers, standardised values (winsorised at 3), share of values filled in."""
    d, _ = build(year)
    if groups is not None:
        d = d[d.group.isin(groups)]
    cols = [c for c in d if c.startswith(tuple(blocks)) and c[2:] not in SPREAD]
    X = d[cols]
    keep = X.isna().mean(axis=1) <= complete
    d, X = d[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    X = X.loc[:, X.apply(lambda v: v.std() > 0 and v.value_counts(normalize=True).iloc[0] < 0.97)]
    return d, X


def standard(X):
    """Centre and scale, clip at 3 s.d., then fill missing values from the leading components of the others."""
    Z = X.to_numpy(float)
    lo, hi = np.nanpercentile(Z, [1, 99], axis=0)
    Z = np.clip(Z, lo, hi)
    Z = (Z - np.nanmean(Z, 0)) / np.nanstd(Z, 0)
    Z = np.clip(Z, -3, 3)
    gap = np.isnan(Z)
    if gap.any():
        F = np.where(gap, 0, Z)
        for _ in range(50):
            u, s, v = np.linalg.svd(F - F.mean(0), full_matrices=False)
            low = (u[:, :6] * s[:6]) @ v[:6] + F.mean(0)
            new = np.where(gap, low, Z)
            if np.abs(new - F).max() < 1e-3:
                break
            F = new
        Z = F
    return Z, gap.mean()


if __name__ == "__main__":
    for y in YEARS:
        d, ratio = build(y)
        d = positions(d)
        print(y, len(d), "sites", d.trust.nunique(), "trusts", d.groupby("type").size().to_dict())
        cols = [c for c in d if c[:2] in ("e_", "n_")]
        print("missing %", (100 * d[cols].isna().mean()).round(0).loc[lambda v: v > 0].to_dict())
        print(
            "rows with up to 20 % missing",
            (d[[c for c in cols if c[:2] == "e_"]].isna().mean(axis=1) <= 0.2)
            .groupby(d.type)
            .agg(["sum", "size"])
            .to_dict(),
        )
        same = {}
        for c in ratio:  # how often a trust reports one ratio for three or more of its sites
            v = ratio[c].where(ratio[c] > 0).dropna()
            key = v.map(lambda q: f"{q:.3g}")
            n = key.groupby([d.trust.loc[v.index], key]).transform("size")
            same[c] = (len(v), round(100 * (n > 2).mean(), 1))
        print("same value (3 digits) at three or more sites of a trust, %", same)
        d.to_parquet(PRIV / f"clusters_matrix_{y}.parquet")
