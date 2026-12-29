"""What would more cooling do to demand on hot days? (scenarios/INTERVENTIONS.md, part C and D1 at the metered sites)

Cooling = share of the floor area with air conditioning or mixed mode (display energy certificates). Reaction to heat = % of mean demand per deg C
above 16 deg C (readings; within month and type of day). Acute hospitals with CHP are left out.
Bounds: more cooling never lowers demand in heat (lower limit 0); cooled sites would react at least as strongly as the others with equal
cooling (upper limit = raw difference). No mechanism is assumed.

    python intervention_cooling.py      -> interventions/cooling.csv
"""

import numpy as np
import pandas as pd
from scenario_base import HOME, PRIVATE, ROOT, four, panel

OUT = HOME / "interventions"


def main():
    a = panel()
    g = four(a)
    t = pd.read_parquet(PRIVATE / "clinical_sites.parquet").set_index("site").reindex(a["site"])
    dec = (
        pd.read_parquet(ROOT / "code/data/interim/dec_sites.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
        .reindex(a["site"])
    )
    with np.load(PRIVATE / "baseline_slopes.npz") as z:
        s = {k: z[k] for k in z.files}
    with np.load(PRIVATE / "rich_sites.npz") as z:
        large = z["large|s2026|summer|extreme"]
    Y = {
        "readings, daily mean": t.heat_mean.to_numpy(float),
        "readings, daily peak": t.heat_peak.to_numpy(float),
        "error of the forecast without weather (day 3)": s[
            "error of the forecast without weather|2|heat"
        ],
        "Chronos-3 Large, hottest days of 2026 (%)": large,
        "readings, cold (check)": -t.cold_mean.to_numpy(float)
        if np.nanmean(t.cold_mean) < 0
        else t.cold_mean.to_numpy(float),
    }
    ac, cooled, vent = (
        dec[c].to_numpy(float) for c in ("dec_ac_share", "dec_cooled_share", "dec_mech_vent_share")
    )
    X = {
        "cooled share of the area": cooled,
        "cooled or mechanically ventilated": np.minimum(cooled + vent, 1),
        "any air conditioning (share of buildings)": ac,
        "cooling power per m2 (rank)": pd.Series(dec.dec_ac_kw_m2.to_numpy(float))
        .rank(pct=True)
        .to_numpy(),
    }
    trust = pd.factorize(a["trust"])[0]
    w = np.random.default_rng(6).exponential(size=(3001, trust.max() + 1))
    w[0] = 1
    rows = []
    for yn, y in Y.items():
        for xn, x in X.items():
            for sample, m in (
                ("without acute CHP", g != 1),
                ("other inpatient", g == 2),
                ("other clinical", g == 3),
            ):
                k = m & np.isfinite(y) & np.isfinite(x)
                if k.sum() < 12 or np.std(x[k]) == 0:
                    continue
                D = np.column_stack([x, *(g == j for j in (0, 2, 3))]).astype(float)[k]
                D = D[:, [0, *(i for i in range(1, 4) if D[:, i].sum() > 0)]]
                u = w[:, trust[k]]
                b = np.linalg.solve(
                    np.einsum("dn,ni,nj->dij", u, D, D) + 1e-9 * np.eye(D.shape[1]),
                    np.einsum("dn,ni,n->di", u, D, y[k])[..., None],
                )[:, 0, 0]
                rows.append(
                    (
                        yn,
                        xn,
                        sample,
                        b[0],
                        *np.percentile(b[1:], [2.5, 97.5]),
                        np.average(y[k]),
                        k.sum(),
                        int((x[k] > 0.5).sum()),
                    )
                )
    out = pd.DataFrame(
        rows,
        columns=[
            "outcome",
            "cooling",
            "sample",
            "difference",
            "lo",
            "hi",
            "mean",
            "sites",
            "sites_above_half",
        ],
    )
    out.to_csv(OUT / "cooling.csv", index=False)
    print(out.round(2).to_string())
    # D1 at the metered sites: heat reaction of sites that reported overheating in any of three years.
    rep = np.zeros(77)
    for y in ("2023_24", "2024_25", "2025_26"):
        e = (
            pd.read_parquet(ROOT / f"code/data/interim/eric_{y}_site.parquet")
            .drop_duplicates("site_code")
            .set_index("site_code")
            .overheating_occurrences.reindex(a["site"])
        )
        rep = np.fmax(rep, (e > 0).where(e.notna()).astype(float).to_numpy())
    k = (g != 1) & np.isfinite(rep)
    for yn in list(Y)[:3]:
        y = Y[yn]
        print(
            yn,
            "sites with a report",
            int(rep[k].sum()),
            "median reaction with",
            round(np.nanmedian(y[k & (rep == 1)]), 2),
            "without",
            round(np.nanmedian(y[k & (rep == 0)]), 2),
        )


if __name__ == "__main__":
    main()
