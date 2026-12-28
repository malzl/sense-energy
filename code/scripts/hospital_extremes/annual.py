"""What a hot summer, a cold winter and a warmer climate mean for the largest daily peak of the year.

One year of measured demand (April 2025 to March 2026) receives the change that the relation of each site gives for
other weather. This is not a forecast: it shows size and season of the yearly maximum.
1. Season of the yearly maximum of the daily peak, today, in the weather of summer 2026 and winter 2010-11, and in
   a climate 2, 3 and 4 deg C warmer than before industry.
2. The same with gas replaced by heat pumps (assumptions below), at sites without combined heat and power.
3. The spread of the change of demand over the climate models.
Site values are private. The exported tables hold groups only.
"""

import json
import sys

import numpy as np
import pandas as pd
from climate import apply
from response import ci, curve, frame, observed, windows
from scenario_base import FOUR, HOME, PRIVATE, ROOT, four, panel
from scenario_results import SEASONS, relation
from sites import reaction, traits
from weather_inputs import issued, variant

sys.path.insert(0, str(ROOT / "code/src"))
from sense_energy.analysis.estates import DEFAULTS, cop_ashp  # noqa: E402

# Heat pump case: the headroom model of this project (analysis/estates.py). Boiler efficiency, a base of heat
# that does not depend on weather, space heating in proportion to degrees below a base temperature, and the
# air-source curve of Staffell et al. (2012) at a flow temperature of 55 deg C. Heat is spread evenly over the day.
BOILER, BASE = DEFAULTS["boiler_efficiency"], DEFAULTS["base_temp_c"]
FLAT = json.loads((ROOT / "code/reports/estates/summary.json").read_text())
FLAT = next(
    v["base_share"]
    for v in [FLAT, *[x for x in FLAT.values() if isinstance(x, dict)]]
    if "base_share" in v
)


def years(a):
    """Daily mean temperature of the first window of each issue over one year, in each weather."""
    n = 365
    T0 = windows(a, issued()[0])[:n, :, 0]
    R = windows(a, variant("realised", a)[0])[:n, :, 0]
    out = {"today": R}
    mon = a["month"][a["anchors"]][:n]
    event = R.copy()
    for name, m in [("s2026", (6, 7, 8, 9)), ("w2010", (11, 12, 1, 2))]:
        k = np.isin(mon, m)
        event[k] = windows(a, variant(name, a)[0])[:n, :, 0][k]
    out["events"] = event
    for g in ("g2", "g3", "g4"):
        out[g] = R + windows(a, variant(g, a)[0])[:n, :, 0] - T0
    both = event.copy()
    for name, m in [("s2026g2", (6, 7, 8, 9)), ("w2010g2", (11, 12, 1, 2))]:
        k = np.isin(mon, m)
        both[k] = windows(a, variant(name, a)[0])[:n, :, 0][k]
    out["events g2"] = both
    return out, mon


def main():
    a = panel()
    grp = four(a)
    f = frame(a)
    T, mon = years(a)
    y, peak = (v[:365, :, 0] for v in observed(a))
    x = traits(a)
    beta, bmean = reaction(a, "peak"), reaction(a)
    enough = (np.isfinite(peak).mean(0) > 0.8) & np.isfinite(beta).all(1)
    ratio = x.gas_to_elec.to_numpy()
    gas = enough & (a["chp"] == 0) & np.isfinite(ratio) & (ratio > 0)
    hdd = np.maximum(BASE - T["today"], 0)
    print("sites with a full year", enough.sum(), "with gas and without CHP", gas.sum())
    rows, store = [], {}
    for name, t in T.items():
        p = peak + ((curve(t) - curve(T["today"])) * beta).sum(-1)
        need = 100 * ratio * BOILER * (FLAT + (1 - FLAT) * np.maximum(BASE - t, 0) / hdd.mean(0))
        store[name, "today"], store[name, "heat pumps"] = p, p + need / cop_ashp(t)
        for case in ("today", "heat pumps"):
            z = store[name, case]
            top = np.where(np.isfinite(z), z, -np.inf)
            when, size = mon[top.argmax(0)], top.max(0)
            summer, winter = np.isin(when, (5, 6, 7, 8, 9)), np.isin(when, (11, 12, 1, 2, 3))
            use = gas if case == "heat pumps" else enough
            for g in range(6):
                j = use & ((grp == g) if g < 4 else gas if g == 4 else use)
                if j.sum() < 3:
                    continue
                label = (FOUR + ["Sites with gas, without CHP", "All sites"])[g]
                base = np.where(
                    np.isfinite(store["today", "today"]), store["today", "today"], -np.inf
                ).max(0)
                hot = np.where(np.isin(mon, (6, 7, 8))[:, None], top, -np.inf).max(0)
                cold = np.where(np.isin(mon, (12, 1, 2))[:, None], top, -np.inf).max(0)
                rows.append(
                    (
                        name,
                        case,
                        label,
                        j.sum(),
                        summer[j].mean(),
                        winter[j].mean(),
                        np.median(size[j]),
                        np.median((size / base)[j]),
                        np.median(hot[j]),
                        np.median(cold[j]),
                    )
                )
    r = pd.DataFrame(
        rows,
        columns=[
            "weather",
            "case",
            "group",
            "sites",
            "share_summer",
            "share_winter",
            "peak_median",
            "ratio_median",
            "summer_peak",
            "winter_peak",
        ],
    )
    r.to_csv(HOME / "annual_peak.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(2).to_string())
    # Connection capacity from the returns, where the meters cover the site (reported maximum within a factor of 2).
    kw = 2 * a["scale"] / 100
    now = kw * np.where(np.isfinite(peak), peak, -np.inf).max(0)
    cap = x.capacity_kva.to_numpy() * 0.95
    flag = (
        pd.read_csv(ROOT / "code/reports/estates/coverage_flags.csv")
        .set_index("site_code")
        .coverage_flag.reindex(a["site"])
    )
    ok = enough & (cap > 0) & flag.isin(["ok", "chp_mismatch"]).to_numpy() & (now < cap)
    print("sites with capacity", ok.sum(), "with gas, without CHP", (ok & gas).sum())
    use = []
    for (name, case), z in store.items():
        j = ok & gas if case == "heat pumps" else ok
        k = ok & gas
        u = kw * np.where(np.isfinite(z), z, -np.inf).max(0) / cap
        print(
            f"{name:10s} {case:11s} median use of the connection {np.median(u[j]):.2f}, above capacity {int((u[j] > 1).sum())} of {j.sum()}"
        )
        use.append(
            (name, case, j.sum(), np.median(u[j]), (u[j] > 1).sum(), k.sum(), (u[k] > 1).sum())
        )
    pd.DataFrame(
        use, columns=["weather", "case", "sites", "median_use", "above", "sites_gas", "above_gas"]
    ).to_csv(HOME / "connections.csv", index=False)
    print("weather-independent share of heat", round(FLAT, 2))
    np.savez(PRIVATE / "annual.npz", beta_peak=beta, beta_mean=bmean, gas=gas, enough=enough)
    # Spread over the climate models, relation by group.
    s = relation(a, grp)
    base = issued()[0]
    T0 = windows(a, base)
    with np.load(PRIVATE / "climate_changes.npz") as z:
        models, d = z["models"], z["d"]
    rows = []
    for k, level in enumerate((2, 3, 4), 1):
        for i, m in enumerate(models):
            if not np.isfinite(d[i, k, 0, 0, 0, 0]):
                continue
            T1 = windows(a, apply(a, base, issued()[1], np.nan_to_num(d[i, k], nan=1.0))[0])
            dh = curve(T1) - curve(T0)
            for season, months in SEASONS.items():
                q = np.isin(f["month"], months)
                for g in range(4):
                    ok = q & (grp[f["site"]] == g)
                    for o in ("mean", "peak"):
                        c = s[o, g] @ dh[ok].mean(0)
                        rows.append(
                            (level, m, season, o, FOUR[g], (T1 - T0)[ok].mean(), c[0], *ci(c[1:]))
                        )
        print("level", level, flush=True)
    t = pd.DataFrame(
        rows,
        columns=["level", "model", "season", "outcome", "group", "warming", "change", "lo", "hi"],
    )
    t.to_csv(HOME / "climate_spread.csv", index=False)
    s = (
        t[t.outcome.eq("mean")]
        .groupby(["level", "season", "group"], sort=False)[["warming", "change"]]
        .agg(["median", "min", "max"])
    )
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
