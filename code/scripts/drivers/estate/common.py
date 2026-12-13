"""Shared data for the estate-change thread: sites, trusts, PSDS projects, ERIC changes.

Paths, the daily site panel (``weather_causal.panel``), each site's trust (ERIC trust code;
site-code prefix or organisation name where a site is missing from the returns), the PSDS NHS
projects matched to our trusts and named sites, the three estates returns side by side, and
whole-trust bootstrap helpers.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
INTERIM = ROOT / "code/data/interim"
PROCESSED = ROOT / "code/data/processed"
EXPERIMENTS = ROOT / "results/experiments"
OUT = EXPERIMENTS / "drivers/estate"
DRAWS, SEED = 3999, 20261209
RETURNS = ("2023_24", "2024_25", "2025_26")
TZ = "Europe/London"

#: Former names of panel trusts in the PSDS lists (normalised keys).
TRUST_ALIASES = {
    "homerton hospital": "homerton healthcare",
    "york hospital": "york and scarborough hospitals",
    "royal devon and exeter": "royal devon healthcare",
}
#: Words that do not identify a site in a project summary.
GENERIC = {
    "hospital",
    "hospitals",
    "general",
    "district",
    "university",
    "the",
    "and",
    "of",
    "nhs",
    "royal",
    "community",
    "health",
    "healthcare",
}


#: Meter stamps are local wall-clock time stored with a UTC label (coordinator's check, see
#: ``code/scripts/drivers/rhythm/common.py``): read the hour as stored, never convert it.
STORED_IS_LOCAL = True


def local_clock(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive local wall-clock times of the stored meter stamps."""
    if STORED_IS_LOCAL:
        return index.tz_localize(None) if index.tz is not None else index
    return index.tz_convert(TZ).tz_localize(None)


def norm_trust(name: str) -> str:
    s = str(name).split(",")[0].split(":")[0].lower().replace("&", "and").replace("’", "'")
    s = re.sub(r"\bnhs\b|\bfoundation\b|\btrust\b|\bthe\b|\buniversity\b|\bteaching\b", " ", s)
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return TRUST_ALIASES.get(s, s)


def _words(s: str) -> list[str]:
    s = str(s).lower().replace("’", "").replace("'", "").replace("&", " and ")
    return re.findall(r"[a-z]+", s)


def panel() -> pd.DataFrame:
    from sense_energy.analysis import weather_causal as wc

    return wc.panel()


def eric() -> dict[str, pd.DataFrame]:
    return {
        y: pd.read_parquet(INTERIM / f"eric_{y}_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
        for y in RETURNS
    }


def site_meta(sites: list[str] | np.ndarray) -> pd.DataFrame:
    """Trust code and name, use, CHP flag and inpatient flag for each site."""
    sites = pd.Index(sites, name="site_code")
    e = eric()
    tc = pd.Series(np.nan, index=sites, dtype=object)
    tn = pd.Series(np.nan, index=sites, dtype=object)
    for y in reversed(RETURNS):
        tc = tc.fillna(e[y]["trust_code"].reindex(sites))
        tn = tn.fillna(e[y]["trust_name"].reindex(sites))
    s = (
        pd.read_parquet(INTERIM / "sites.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    s = s.reindex(sites)
    known = set(tc.dropna())
    prefix = pd.Series([c[:3] for c in sites], index=sites)
    tc = tc.fillna(prefix.where(prefix.isin(known)))
    by_org = (
        pd.DataFrame({"org": s["organisation_name"].str.strip(), "tc": tc})
        .dropna()
        .groupby("org")["tc"]
        .agg(lambda v: v.value_counts().index[0])
    )
    tc = tc.fillna(s["organisation_name"].str.strip().map(by_org))
    names = pd.DataFrame({"tc": tc, "tn": tn}).dropna().drop_duplicates("tc").set_index("tc")["tn"]
    out = pd.DataFrame(index=sites)
    out["trust_code"] = tc
    out["trust_name"] = tc.map(names)
    out["site_name"] = s["site_name"]
    out["site_use"] = s["site_use_type"]
    chp_sites = s["fossil_fuel_led_chp_units_operated_on_site"].fillna(0).gt(0)
    for y in RETURNS:
        chp_sites |= e[y]["chp_units"].reindex(sites).fillna(0).gt(0)
    out["chp"] = chp_sites
    inpatient = {
        "General acute hospital",
        "Community hospital (with inpatient beds)",
        "Mental Health (including Specialist services)",
        "Mental Health and Learning Disabilities",
        "Other inpatient",
        "Specialist hospital (acute only)",
        "Mixed service hospital",
    }
    out["inpatient"] = out["site_use"].isin(inpatient)
    return out


def psds(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """PSDS NHS projects at panel trusts (one row each) and project-site links for the
    panel sites named in the project summaries."""
    proj = pd.read_csv(OUT / "psds_nhs_projects.csv", parse_dates=["complete_by", "works_from"])
    summ = pd.read_csv(OUT / "psds_nhs_summaries.csv")
    proj["stars"] = proj["stars"].fillna("")
    proj["phase"] = proj["phase"].astype(str)
    summ["phase"] = summ["phase"].astype(str)
    keys = meta.dropna(subset=["trust_name"]).drop_duplicates("trust_code")
    keys = dict(zip(keys["trust_name"].map(norm_trust), keys["trust_code"], strict=True))
    proj["trust_code"] = proj["recipient"].map(norm_trust).map(keys)
    proj = proj[proj["trust_code"].notna()].reset_index(drop=True)
    proj["project_id"] = [f"P{i:03d}" for i in range(len(proj))]
    links = []
    text = summ.set_index(["phase", "key"])["text"]
    rec = summ.set_index(["phase", "key"])["recipient"]
    for p in proj.itertuples():
        k = (p.phase, p.key)
        if k not in text.index:
            continue
        body = str(text.loc[k])
        for name in {str(rec.loc[k]), p.recipient}:
            body = body.replace(name, " ")
        body = re.sub(r"[A-Z][A-Za-z’' ]+ NHS (Foundation )?Trust", " ", body)
        words = set(_words(body))
        for site, row in meta[meta["trust_code"] == p.trust_code].iterrows():
            tokens = [w for w in _words(row["site_name"]) if w not in GENERIC]
            if tokens and all(t in words for t in tokens):
                links.append({"project_id": p.project_id, "site_code": site})
    return proj, pd.DataFrame(links, columns=["project_id", "site_code"])


def eric_changes(sites) -> pd.DataFrame:
    """Field values in the three returns and change flags for the two return pairs."""
    e = eric()
    sites = pd.Index(sites, name="site_code")
    out = pd.DataFrame(index=sites)
    fields = ["heat_pumps", "led_pct", "solar_generated_kwh", "chp_units", "gia_m2", "elec_kwh"]
    for f in fields:
        for y in RETURNS:
            out[f"{f}_{y}"] = e[y][f].reindex(sites) if f in e[y] else np.nan
    for y in RETURNS[1:]:
        out[f"chp_elec_kw_{y}"] = e[y]["chp_elec_kw"].reindex(sites)
    pos = lambda s: s.fillna(0) > 0  # noqa: E731
    for a, b, tag in (("2023_24", "2024_25", "fy2425"), ("2024_25", "2025_26", "fy2526")):
        both = out[f"led_pct_{a}"].notna() & out[f"led_pct_{b}"].notna()
        out[f"in_both_{tag}"] = both
        out[f"hp_up_{tag}"] = both & (
            out[f"heat_pumps_{b}"].fillna(0) > out[f"heat_pumps_{a}"].fillna(0)
        )
        out[f"led_change_{tag}"] = (out[f"led_pct_{b}"] - out[f"led_pct_{a}"]).where(both)
        sa, sb = out[f"solar_generated_kwh_{a}"], out[f"solar_generated_kwh_{b}"]
        out[f"solar_up_{tag}"] = both & ((~pos(sa) & pos(sb)) | (pos(sa) & (sb > 1.5 * sa)))
        out[f"chp_change_{tag}"] = both & (
            out[f"chp_units_{b}"].fillna(0) != out[f"chp_units_{a}"].fillna(0)
        )
        ga, gb = out[f"gia_m2_{a}"], out[f"gia_m2_{b}"]
        out[f"gia_change_{tag}"] = both & ((gb / ga - 1).abs() > 0.05)
    a, b = out["chp_elec_kw_2024_25"], out["chp_elec_kw_2025_26"]
    out["chp_change_fy2526"] |= (a.fillna(0) - b.fillna(0)).abs() > 0.2 * np.maximum(a.fillna(0), 1)
    # a heat-pump count that falls and returns is a reporting gap, not two installations
    hp = out[[f"heat_pumps_{y}" for y in RETURNS]].fillna(0).to_numpy()
    flicker = (hp[:, 1] < hp[:, 0]) & (hp[:, 2] >= hp[:, 0])
    out.loc[flicker, "hp_up_fy2526"] = False
    out["hp_flicker"] = flicker
    return out


def trust_boot(
    stat, trusts: pd.Series, draws: int = DRAWS, seed: int = SEED, strata: pd.Series | None = None
) -> np.ndarray:
    """``stat(index)`` on ``draws`` resamples of whole trusts (within ``strata`` if given);
    ``trusts`` maps each row position to its trust. Returns the draws."""
    rng = np.random.default_rng(seed)
    t = pd.Series(np.asarray(trusts))
    groups = {k: np.flatnonzero(t.to_numpy() == k) for k in t.unique()}
    if strata is None:
        strata = pd.Series("all", index=t.index)
    st = pd.Series(np.asarray(strata))
    pools = {s: np.array(sorted(t[st.to_numpy() == s].unique()), dtype=object) for s in st.unique()}
    out = np.empty(draws)
    for i in range(draws):
        idx = []
        for pool in pools.values():
            pick = rng.choice(pool, len(pool), replace=True)
            idx.extend(groups[k] for k in pick)
        out[i] = stat(np.concatenate(idx))
    return out


def interval(draws: np.ndarray) -> tuple[float, float]:
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def winter_of(dates: pd.Series) -> pd.Series:
    """Winter label (year of the January) for November to March days, else NaN."""
    d = pd.to_datetime(dates)
    w = np.where(d.dt.month >= 11, d.dt.year + 1, d.dt.year).astype(float)
    return pd.Series(np.where(d.dt.month.isin([11, 12, 1, 2, 3]), w, np.nan), index=dates.index)
