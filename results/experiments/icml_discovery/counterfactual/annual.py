"""Reassess reported solar generation at English NHS funding locations.

Use the local GBE list, linked at trust-postcode level, and the 2022/23–2025/26
annual ERIC returns. Produce aggregate tables only.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from sense_energy.config import EXTERNAL_DIR, INTERIM_DIR

HERE = Path(__file__).resolve().parent
YEARS = (22, 23, 24, 25)


def code(v):
    if pd.isna(v):
        return ""
    return re.sub("[^0-9A-Z]", "", str(v).upper())


def fund(by_name=False):
    src = pd.read_csv(EXTERNAL_DIR / "gbe_solar" / "gbe-nhs-solar-projects.csv", encoding="latin-1")
    return {
        (code(r[1 if by_name else 0]), code(pc))
        for r in src.itertuples(index=False, name=None)
        for pc in re.split("[,;]", str(r[3]))
        if code(pc)
    }


def read(y):
    if y == 22:
        a = pd.read_csv(
            EXTERNAL_DIR / "eric_2022_23/site.csv", encoding="latin-1", low_memory=False
        )
        out = a[
            ["Trust Code", "Site Code", "Post Code", "Solar electricity generated (kWh)"]
        ].copy()
        out.columns = ["trust_code", "site_code", "postcode", "solar_generated_kwh"]
        out["solar_generated_kwh"] = pd.to_numeric(
            out.solar_generated_kwh.str.replace(",", ""), errors="coerce"
        )
    else:
        out = pd.read_parquet(INTERIM_DIR / f"eric_20{y}_{y + 1}_site.parquet")
    for c in ("trust_code", "site_code", "postcode"):
        out[c] = out[c].map(code)
    out = out[
        out.postcode.str.fullmatch("[A-Z]{1,2}[0-9][0-9A-Z]?[0-9][A-Z]{2}") & out.trust_code.ne("")
    ]
    assert out.site_code.is_unique
    return out


def units():
    awards = fund()
    listed = {pc for t, pc in awards}
    key = ["trust_code", "postcode"]
    # Preserve the unit definition from the last return before the funding year.
    base = read(24)
    base["acute"] = base.site_type.str.contains("acute", case=False).astype(int)
    base["mental"] = base.site_type.str.contains("mental", case=False).astype(int)
    base["nonin"] = base.site_type.str.contains("non inpatient", case=False).astype(int)
    base["chp"] = (base.chp_units > 0).astype(int)
    a = base.groupby(key).agg(
        n_sites=("site_code", "size"),
        area=("gia_m2", "sum"),
        elec=("elec_kwh", "sum"),
        gas=("gas_kwh", "sum"),
        acute=("acute", "max"),
        mental=("mental", "max"),
        nonin=("nonin", "max"),
        chp=("chp", "max"),
        region=("commissioning_region", "first"),
    )
    a["code_match"] = a.index.isin(awards)
    names = base.groupby(key).trust_name.first().map(code)
    award_names = fund(True)
    a["treated"] = [(name, pc) in award_names for (tr, pc), name in names.items()]
    a["listed"] = a.index.get_level_values(1).isin(listed)
    a["ambiguous"] = (~a.treated) & a.index.get_level_values(1).isin(listed)
    a["trust_any"] = names.isin({t for t, pc in award_names})
    for y in YEARS:
        d = read(y)
        gp = d.groupby(key)
        a[f"s{y}"] = gp.solar_generated_kwh.sum(min_count=1) / 1e3
        a[f"n{y}"] = gp.solar_generated_kwh.count().reindex(a.index, fill_value=0)
        a[f"present{y}"] = gp.size().reindex(a.index, fill_value=0)
        a[f"ids{y}"] = gp.site_code.agg(lambda s: tuple(sorted(s)))
        if y > 22:
            a[f"a{y}"] = gp.gia_m2.sum(min_count=1)
            a[f"g{y}"] = gp.gas_kwh.sum(min_count=1)
            a[f"e{y}"] = gp.elec_kwh.sum(min_count=1)
            a[f"v{y}"] = gp.ev_charge_points.sum(min_count=1)
            a[f"h{y}"] = gp.heat_pumps.sum(min_count=1)
    return a.reset_index()


def national(d):
    """Treat as exposure to a funding list. Estimate contrasts in the overlap population."""
    from scipy.special import expit

    q = d.copy()
    p = read(24)
    src = pd.read_csv(EXTERNAL_DIR / "gbe_solar" / "gbe-nhs-solar-projects.csv", encoding="latin-1")
    code_name = set(zip(p.trust_code, p.trust_name.map(code), strict=True))
    audit = {
        "award_rows": len(src),
        "distinct_postcodes": len({pc for t, pc in fund()}),
        "codes_in_returns": sum(code(t) in set(p.trust_code) for t in src.iloc[:, 0]),
        "names_in_returns": sum(code(t) in set(p.trust_name.map(code)) for t in src.iloc[:, 1]),
        "code_name_matches": sum(
            (code(t), code(n)) in code_name
            for t, n in src.iloc[:, :2].itertuples(index=False, name=None)
        ),
        "code_pc_pairs": int(q.code_match.sum()),
        "name_pc_pairs": int(q.treated.sum()),
        "zip_only_pairs": int(q.listed.sum()),
        "zip_only_distinct": q.loc[q.listed, "postcode"].nunique(),
        "name_pc_trusts": q.loc[q.treated, "trust_code"].nunique(),
        "eligible_pre": int((q.treated & q.s24.notna()).sum()),
        "eligible_pre_post": int((q.treated & q.s24.notna() & q.s25.notna()).sum()),
    }
    pd.DataFrame([audit]).to_csv(HERE / "linkage.csv", index=False)
    print(audit, flush=True)
    # The years below are labelled by start of the corresponding financial year.
    required = ["s22", "s23", "s24", "s25"]
    complete = q[required].notna().all(axis=1)
    exact = q[~q.ambiguous & complete].copy()
    stable = exact.loc[
        (exact.ids22 == exact.ids24) & (exact.ids23 == exact.ids24) & (exact.ids25 == exact.ids24)
    ]
    postonly = q[~q.ambiguous & q.s24.notna() & q.s25.notna()]
    names_only = q[complete & (q.treated | ~q.listed)].copy()
    names_only = names_only[names_only.treated | ~names_only.trust_any]
    ziponly = q[complete].copy()
    ziponly["treated"] = ziponly.listed
    # Coarsened comparisons and restrictions probe different sources of selection.
    mixed = exact.groupby("trust_code").treated.transform("nunique") == 2
    strata = [
        ("raw changes", exact, "raw"),
        ("overlap", exact, "adjusted"),
        ("baseline solar", exact, "solar"),
        ("within trust", exact[mixed], "within"),
        ("untreated trusts only", names_only, "adjusted"),
        ("stable sites", stable, "adjusted"),
        ("without panel history", postonly, "adjusted"),
        ("postcode only", ziponly, "adjusted"),
        ("no previous solar", exact[exact[required[:-1]].max(axis=1) == 0], "adjusted"),
    ]
    results = []
    for spec, g, model in strata:
        g = g.reset_index(drop=True)
        a = g.treated.to_numpy(float)
        grp, groups = pd.factorize(g.trust_code)
        n = len(groups)
        f = g[["acute", "mental", "nonin", "chp"]].astype(float)
        f[["log_area", "log_elec", "log_gas", "log_sites"]] = np.log1p(
            g[["area", "elec", "gas", "n_sites"]].clip(lower=0).to_numpy()
        )
        f = pd.concat([f, pd.get_dummies(g.region, drop_first=True, dtype=float)], axis=1)
        if model == "solar":
            f["has_solar_24"] = (g.s24 > 0).astype(float)
            f["solar_24"] = np.log1p(g.s24)
            f["solar_23"] = np.log1p(g.s23)
        f = f.loc[:, f.std() > 1e-8]
        f = ((f - f.mean()) / f.std()).to_numpy()
        x = np.column_stack([np.ones(len(g)), f])
        outcomes = {}
        for y in (22, 23, 24):
            if g[f"s{y}"].isna().any() or g[f"s{y + 1}"].isna().any():
                continue
            outcomes[f"positive_{y + 1}"] = 100 * (
                (g[f"s{y + 1}"] > 0).astype(float) - (g[f"s{y}"] > 0)
            )
            outcomes[f"MWh_{y + 1}"] = g[f"s{y + 1}"] - g[f"s{y}"]
            outcomes[f"kWh_m2_{y + 1}"] = (
                1000 * (g[f"s{y + 1}"] - g[f"s{y}"]) / g.area.replace(0, np.nan)
            )
        outcomes["new_positive_25"] = 100 * ((g.s25 > 0) & (g.s24 == 0)).astype(float)
        outcomes["new_pumps_25"] = 100 * ((g.h25 > 0) & (g.h24 == 0)).astype(float).where(
            g.h24.notna() & g.h25.notna()
        )
        outcomes["new_ev_25"] = 100 * ((g.v25 > 0) & (g.v24 == 0)).astype(float).where(
            g.v24.notna() & g.v25.notna()
        )
        outcomes["area_pct_25"] = 100 * np.log((g.a25 / g.a24).where((g.a24 > 0) & (g.a25 > 0)))
        if "positive_23" in outcomes:
            outcomes["acceleration_positive"] = (
                outcomes["positive_25"] - (outcomes["positive_23"] + outcomes["positive_24"]) / 2
            )
            outcomes["acceleration_MWh"] = (
                outcomes["MWh_25"] - (outcomes["MWh_23"] + outcomes["MWh_24"]) / 2
            )
        y = pd.DataFrame(outcomes).to_numpy()
        valid = np.isfinite(y).astype(float)
        y = np.where(np.isfinite(y), y, 0.0)
        # Fit propensity scores with a weak ridge penalty solely to prevent divergence
        # under resampling. Use overlap weights, which bound each site's influence.
        beta = np.zeros(x.shape[1])
        beta[0] = np.log(a.mean() / (1 - a.mean()))

        def weights(freq, init, model=model, x=x, a=a, grp=grp):
            if model in ("adjusted", "solar"):
                b = init.copy()
                for _ in range(25):
                    prob = expit(x @ b)
                    h = x.T @ (x * (freq * prob * (1 - prob))[:, None]) + 0.25 * np.eye(x.shape[1])
                    shift = np.linalg.solve(h, x.T @ (freq * (a - prob)) - 0.25 * b)
                    b += shift / max(1, np.linalg.norm(shift))
                    if np.max(np.abs(shift)) < 1e-8:
                        break
                if np.max(np.abs(shift)) >= 1e-6:
                    raise RuntimeError("The propensity update did not converge")
                prob = expit(x @ b)
                return freq * np.where(a, 1 - prob, prob), b
            if model == "within":
                prob = np.bincount(grp, a) / np.bincount(grp)
                return freq * np.where(a, 1 - prob[grp], prob[grp]), init
            return freq, init

        def means(w, a=a, y=y, valid=valid):
            z = np.stack([a * w, (1 - a) * w])
            return (z @ y) / (z @ valid)

        w, beta = weights(np.ones(len(g)), beta)
        estimates = means(w)
        delta = estimates[0] - estimates[1]

        def ess(w):
            return (w.sum() ** 2) / (w @ w)

        imbalance = np.max(np.abs((w * a) @ f / (w @ a) - (w * (1 - a)) @ f / (w @ (1 - a))))
        rng = np.random.default_rng(11611)
        boot = []
        for u in rng.exponential(size=(999, n)):
            u /= u.mean()
            freq = u[grp]
            ww, _ = weights(freq, beta)
            v = means(ww)
            boot.append(v[0] - v[1])
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        for k, name in enumerate(outcomes):
            results.append(
                dict(
                    spec=spec,
                    outcome=name,
                    n_t=int(a.sum()),
                    n_c=int((1 - a).sum()),
                    observed_t=int(a @ valid[:, k]),
                    observed_c=int((1 - a) @ valid[:, k]),
                    trusts=n,
                    listed_trusts=len(np.unique(grp[a > 0])),
                    ess_t=ess(w * a),
                    ess_c=ess(w * (1 - a)),
                    max_abs_std_difference=imbalance,
                    listed=estimates[0, k],
                    unlisted=estimates[1, k],
                    difference=delta[k],
                    low=lo[k],
                    high=hi[k],
                )
            )
        print(
            spec,
            "n",
            len(g),
            a.sum(),
            "overlap imbalance",
            round(imbalance, 3),
            [
                (name, round(delta[k], 2), round(lo[k], 2), round(hi[k], 2))
                for k, name in enumerate(outcomes)
                if name in ("positive_25", "MWh_25", "acceleration_positive")
            ],
            flush=True,
        )
    pd.DataFrame(results).to_csv(HERE / "annual_comparisons.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    national(units())
