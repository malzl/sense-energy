"""H1: does a PSDS heat-pump project raise winter import and steepen the cold slope?

Hypothesis (stated before the test): sites at trusts with PSDS heat-pump projects import more
electricity in winter, and respond more steeply to cold, after the project than before,
compared with sites at trusts without any PSDS project (difference in differences).

Dating assumption. PSDS publishes award phases and funded financial years, not completion
dates. A project is taken as commissioned by 31 March of its last funded year (phase 3a
single-year: 2022/23; 3a one asterisk: 2023/24; 3a two asterisks: 2024/25; 3b single-year:
2023/24; 3b one or two asterisks: 2024/25; 3c single-year: 2024/25; later ones end after
March 2025 and have no full winter after them in the record). Winters before that date are
"before" (the delivery winters included, so delays bias the estimate towards zero), winters
that start after it are "after". A check drops the last winter before the date.

Measure. For each site and winter (November to March; the winter of 2022/23 starts on 7
December), OLS of log daily mean kW on the cold dose (degrees below 14 C), solar radiation,
weekday, bank holidays and the Christmas period. Each winter's model predicts the site's
demand on the same reference days (all its winter days): the weather-normalised winter import.
The cold slope is the cold-dose coefficient (% for each degree-day).

Groups. Trust level (as stated): every panel site of a trust whose first PSDS heat-pump
project ends by March 2025 (date: that project's end). Site level: the sites the project
summaries name. Placebo: the unnamed sites of the same trusts. Controls: the sites of trusts
with no PSDS project in phases 3a to 4 (phases 1 and 2 ended before the record). For each
treated site, its before-after change minus the mean change of the controls over the same
winters; averaged over treated sites. 95% intervals: 3,999 draws of whole trusts, treated and
control trusts resampled separately.

Second check: the estates returns. Sites whose reported heat-pump count rose between
2023/24 and 2024/25 or between 2024/25 and 2025/26 (a fall-and-return is a reporting gap),
against sites with an unchanged count at trusts without PSDS projects; after = winter 2025/26.

Outputs: ``h1_site_changes.csv``, ``h1_winters.csv``, ``h1_effects.csv``, ``h1_summary.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

MIN_WINTER_DAYS = 60
LAST_DATE = pd.Timestamp("2025-04-01")  # a full winter must follow the commissioning date


def design(d: pd.DataFrame) -> np.ndarray:
    dow = pd.get_dummies(d["date"].dt.dayofweek).reindex(columns=range(7), fill_value=0)
    return np.column_stack(
        [
            np.ones(len(d)),
            d["hdd14"].to_numpy(),
            d["solar_kwh_m2"].to_numpy(),
            d["holiday"].to_numpy(),
            d["christmas"].to_numpy(),
            dow.to_numpy(float)[:, 1:],
        ]
    ).astype(float)


def winters(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(winter=c.winter_of(df["date"])).dropna(
        subset=["winter", "log_kw", "hdd14", "solar_kwh_m2"]
    )
    rows = []
    for site, g in d.groupby("site_code"):
        xr = design(g)
        for w, gw in g.groupby("winter"):
            if len(gw) < MIN_WINTER_DAYS:
                continue
            x, y = design(gw), gw["log_kw"].to_numpy()
            beta, *_ = np.linalg.lstsq(x, y, rcond=None)
            smear = float(np.mean(np.exp(y - x @ beta)))
            rows.append(
                {
                    "site_code": site,
                    "winter": int(w),
                    "days": len(gw),
                    "nac_kw": float(np.mean(np.exp(xr @ beta)) * smear),
                    "cold_slope_pct": 100 * float(beta[1]),
                    "raw_kw": float(np.exp(y).mean()),
                }
            )
    return pd.DataFrame(rows)


def change(wt: pd.DataFrame, site: str, date: pd.Timestamp, drop_last_pre: bool = False):
    """Mean log NAC and cold slope after minus before ``date`` for one site."""
    g = wt[wt["site_code"] == site]
    pre = g[g["winter"] <= date.year]
    post = g[g["winter"] >= date.year + 1]
    if drop_last_pre and len(pre) > 1:
        pre = pre[pre["winter"] < pre["winter"].max()]
    if pre.empty or post.empty:
        return np.nan, np.nan
    d_nac = np.log(post["nac_kw"]).mean() - np.log(pre["nac_kw"]).mean()
    d_slope = post["cold_slope_pct"].mean() - pre["cold_slope_pct"].mean()
    return d_nac, d_slope


def build(wt, treated: dict, controls: list, trust: pd.Series, drop_last_pre=False):
    """Long table: each treated site with its date, and every control at each date used."""
    rows = []
    dates = sorted(set(treated.values()))
    for s, t in treated.items():
        dn, ds = change(wt, s, t, drop_last_pre)
        rows.append({"site_code": s, "date": t, "role": "treated", "d_nac": dn, "d_slope": ds})
    for t in dates:
        for s in controls:
            dn, ds = change(wt, s, t, drop_last_pre)
            rows.append({"site_code": s, "date": t, "role": "control", "d_nac": dn, "d_slope": ds})
    out = pd.DataFrame(rows).dropna(subset=["d_nac"])
    out["trust_code"] = out["site_code"].map(trust)
    return out.reset_index(drop=True)


def did(tab: pd.DataFrame, idx: np.ndarray | None = None) -> tuple[float, float]:
    """Mean over treated sites of (own change minus the controls' mean change at its date)."""
    if idx is None:
        idx = np.arange(len(tab))
    role = tab["role"].to_numpy()[idx]
    code = pd.factorize(tab["date"])[0][idx]
    vals = tab[["d_nac", "d_slope"]].to_numpy()[idx]
    ctrl, tr = role == "control", role == "treated"
    if not tr.any() or not ctrl.any():
        return np.nan, np.nan
    k = code.max() + 1
    n = np.bincount(code[ctrl], minlength=k).astype(float)
    out = []
    for j in range(2):
        m = np.bincount(code[ctrl], weights=vals[ctrl, j], minlength=k) / np.where(n > 0, n, np.nan)
        out.append(float(np.nanmean(vals[tr, j] - m[code[tr]])))
    return out[0], out[1]


def effect(tab: pd.DataFrame, label: str) -> dict:
    e_nac, e_slope = did(tab)
    strata = tab["role"]
    draws = np.array(
        [did(tab, idx) for idx in _boot_indices(tab["trust_code"].to_numpy(), strata.to_numpy())]
    )
    lo_n, hi_n = c.interval(draws[:, 0])
    lo_s, hi_s = c.interval(draws[:, 1])
    tr = tab[tab["role"] == "treated"]
    pct = lambda v: 100 * np.expm1(v)  # noqa: E731
    return {
        "group": label,
        "treated_sites": int(len(tr)),
        "treated_trusts": int(tr["trust_code"].nunique()),
        "control_sites": int(tab.loc[tab["role"] == "control", "site_code"].nunique()),
        "control_trusts": int(tab.loc[tab["role"] == "control", "trust_code"].nunique()),
        "winter_import_pct": pct(e_nac),
        "winter_import_lo": pct(lo_n),
        "winter_import_hi": pct(hi_n),
        "cold_slope_pts": e_slope,
        "cold_slope_lo": lo_s,
        "cold_slope_hi": hi_s,
        "share_treated_up": float((tr["d_nac"] > 0).mean()),
    }


def placebo_sites(tab: pd.DataFrame) -> dict:
    """Second check: control sites given the treated sites' dates. Each draw picks as many
    control sites as there are treated sites (distinct trusts where possible), gives them the
    treated dates and compares them with the remaining controls; the share of draws at or
    above the observed effect is a one-sided p-value."""
    rng = np.random.default_rng(c.SEED + 7)
    tr = tab[tab["role"] == "treated"]
    ctl = tab[tab["role"] == "control"]
    obs_nac, obs_slope = did(tab)
    piv_n = ctl.pivot_table(index="site_code", columns="date", values="d_nac")
    piv_s = ctl.pivot_table(index="site_code", columns="date", values="d_slope")
    trust = ctl.drop_duplicates("site_code").set_index("site_code")["trust_code"]
    sites = piv_n.index.to_numpy()
    dates = tr["date"].to_numpy()
    out = np.empty((c.DRAWS, 2))
    for i in range(c.DRAWS):
        order = rng.permutation(len(sites))
        pick, seen = [], set()
        for j in order:
            if trust[sites[j]] not in seen or len(seen) >= trust.nunique():
                pick.append(j)
                seen.add(trust[sites[j]])
            if len(pick) == len(dates):
                break
        rest = np.setdiff1d(np.arange(len(sites)), pick)
        en, es = [], []
        for j, t in zip(pick, dates, strict=True):
            en.append(piv_n.iloc[j][t] - np.nanmean(piv_n.iloc[rest][t]))
            es.append(piv_s.iloc[j][t] - np.nanmean(piv_s.iloc[rest][t]))
        out[i] = np.nanmean(en), np.nanmean(es)
    return {
        "placebo_p_nac": float((np.sum(out[:, 0] >= obs_nac) + 1) / (c.DRAWS + 1)),
        "placebo_p_slope": float((np.sum(out[:, 1] >= obs_slope) + 1) / (c.DRAWS + 1)),
        "placebo_nac_p95_pct": float(100 * np.expm1(np.nanpercentile(out[:, 0], 95))),
    }


def _boot_indices(trusts: np.ndarray, strata: np.ndarray):
    rng = np.random.default_rng(c.SEED)
    groups = {
        (s, k): np.flatnonzero((trusts == k) & (strata == s))
        for s, k in set(zip(strata, trusts, strict=True))
    }
    pools = {s: sorted({k for s2, k in groups if s2 == s}) for s in set(strata)}
    for _ in range(c.DRAWS):
        idx = []
        for s, pool in pools.items():
            for k in rng.choice(pool, len(pool), replace=True):
                idx.append(groups[(s, k)])
        yield np.concatenate(idx)


def run() -> dict:
    df = c.panel()
    sites = pd.Index(sorted(df["site_code"].unique()))
    meta = c.site_meta(sites)
    proj, links = c.psds(meta)
    wt = winters(df)
    wt = wt.merge(meta[["trust_code", "chp"]], left_on="site_code", right_index=True)
    wt.to_csv(c.OUT / "h1_winters.csv", index=False)
    trust = meta["trust_code"]
    late = proj[proj["phase"].isin(["3a", "3b", "3c", "4"])]
    hp = late[late["heat_pump"]]
    first = hp.groupby("trust_code")["complete_by"].min()
    first = first[first <= LAST_DATE]
    ambiguous = set(late.loc[~late["has_summary"], "trust_code"]) - set(first.index)
    control_trusts = sorted(set(trust) - set(late["trust_code"]) - ambiguous)
    controls = list(meta.index[meta["trust_code"].isin(control_trusts)])
    named = links.merge(hp, on="project_id")
    named = named[named["complete_by"] <= LAST_DATE].groupby("site_code")["complete_by"].min()
    trust_level = {s: first[trust[s]] for s in meta.index if trust[s] in first.index}
    site_level = named.to_dict()
    placebo = {s: t for s, t in trust_level.items() if s not in site_level}
    ch = c.eric_changes(sites)
    eric_t = ch.index[(ch["hp_up_fy2425"] | ch["hp_up_fy2526"]) & ~ch["hp_flicker"]]
    eric_treated = {s: LAST_DATE for s in eric_t}
    steady = ch[
        ch[[f"heat_pumps_{y}" for y in c.RETURNS]].notna().all(axis=1)
        & (ch["heat_pumps_2023_24"] == ch["heat_pumps_2024_25"])
        & (ch["heat_pumps_2024_25"] == ch["heat_pumps_2025_26"])
    ].index
    eric_controls = [s for s in steady if s in controls]
    no_chp = list(meta.index[~meta["chp"]])
    specs = {
        "PSDS trust level": (trust_level, controls, False),
        "PSDS named sites": (site_level, controls, False),
        "PSDS unnamed sites (placebo)": (placebo, controls, False),
        "PSDS named sites, last winter before dropped": (site_level, controls, True),
        "PSDS trust level, no CHP": (
            {s: t for s, t in trust_level.items() if s in no_chp},
            [s for s in controls if s in no_chp],
            False,
        ),
        "ERIC heat pumps added": (eric_treated, eric_controls, False),
        "ERIC heat pumps added, no CHP": (
            {s: t for s, t in eric_treated.items() if s in no_chp},
            [s for s in eric_controls if s in no_chp],
            False,
        ),
    }
    effects, tables = [], []
    for label, (tr, ctl, drop) in specs.items():
        tab = build(wt, tr, ctl, trust, drop)
        if (tab["role"] == "treated").sum() == 0:
            continue
        effects.append({**effect(tab, label), **placebo_sites(tab)})
        tables.append(tab.assign(group=label))
    eff = pd.DataFrame(effects)
    eff.to_csv(c.OUT / "h1_effects.csv", index=False)
    long = pd.concat(tables, ignore_index=True)
    long.to_csv(c.OUT / "h1_site_changes.csv", index=False)
    named_hp_eric = ch.loc[list(site_level), [f"heat_pumps_{y}" for y in c.RETURNS]]
    summary = {
        "psds_projects_at_panel_trusts": int(len(proj)),
        "psds_heat_pump_projects_at_panel_trusts": int(proj["heat_pump"].sum()),
        "psds_trusts": int(proj["trust_code"].nunique()),
        "treated_trusts_by_date": {k: str(v.date()) for k, v in first.items()},
        "named_sites": {k: str(v.date()) for k, v in site_level.items()},
        "control_trusts": control_trusts,
        "excluded_ambiguous_trusts": sorted(ambiguous),
        "eric_heat_pump_sites": list(eric_t),
        "named_sites_eric_heat_pumps": named_hp_eric.to_dict("index"),
        "effects": eff.round(3).to_dict("records"),
    }
    (c.OUT / "h1_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(eff.round(2).to_string())
    return summary


if __name__ == "__main__":
    run()
