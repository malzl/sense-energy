"""Sensitivity analyses of protocol section 6 for the benchmark headline and the primary test H1.

    OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/sensitivity.py

Estimands
* Benchmark (test year, lead 1): Chronos-3 Large with history only (32,768 slots) minus the
  long-history LightGBM refitted every 28 days, and minus the static long-history LightGBM;
  equal-site mean of site-scaled WIS differences, 14-day block bootstrap (score.Panel.paired).
* H1 (confirmation holidays, lead 1): arm B (flag) minus arm A (history only), mean over dates of
  the equal-site mean of per-case scaled WIS, period-cluster bootstrap (event_scores.estimate).

Variants
* base: as in the main analysis.
* zeros: targets with the type-1 zero readings reinstated (panel ``y0``).
* eric49: the sites that pass the 2023/24 estates (ERIC) boundary screen, recomputed on the v2
  panel with the rule of sense_energy.analysis.estates.coverage_flags (financial year April
  2023 to March 2024; metered import = mean original reading x half-hours in the year; coverage
  >= 0.8; ratio to ERIC electricity consumption in [0.65, 1.5]; a ratio outside that band at a
  site with CHP units counts as a CHP mismatch, not a pass). Written to sensitivity/eric_screen.csv
  (roster index j only).
* acute: the 11 acute hospitals.
* trust_equal: sites averaged within trusts, trusts weighted equally (benchmark: same blocks;
  H1: within each date).
* block7 / block28: 7- and 28-day blocks (benchmark only; H1 resamples holiday periods).
* delay (benchmark only): last input moved to 23:30 of the day before the issue day, Chronos-3
  Large and the calendar LightGBM, each against its own undelayed forecast and against each
  other (inputs/delay.parquet rows; skipped while the forecasts are missing).

Writes results/experiments/hospital_forecast_v2/sensitivity/{summary.csv, eric_screen.csv}.
"""

import numpy as np
import pandas as pd
from common import DATA, OUT, load_panel
from event_scores import case_losses, estimate, events, forecasts
from score import Panel, test_cases

DEST = OUT / "sensitivity"
FY = ("2023-04-01", "2024-03-31")
DRAWS = 3999


def eric_screen(a, roster):
    eric = (
        pd.read_parquet(DATA / "interim/eric_2023_24_site.parquet")
        .drop_duplicates("site_code")
        .set_index("site_code")
    )
    day = pd.to_datetime(a["day"])
    fy = np.asarray((day >= FY[0]) & (day <= FY[1]))
    y = a["y"][fy]
    cov = np.isfinite(y).mean(0)
    kwh = np.nanmean(y, 0) * fy.sum()
    r = roster.sort_values("j").reset_index(drop=True)
    e = eric.reindex(r.site)
    elec = e.elec_kwh.to_numpy(dtype=float)
    chp = e.chp_units.fillna(0).to_numpy(dtype=float) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(elec > 0, kwh / elec, np.nan)
    outside = (ratio < 0.65) | (ratio > 1.5)
    flag = np.select(
        [~(elec > 0), cov < 0.8, outside & chp, ratio < 0.65, ratio > 1.5],
        ["no_eric", "meter_gaps", "chp_mismatch", "partial_supply", "aggregate_supply"],
        default="ok",
    )
    return pd.DataFrame({"j": r.j, "coverage_fy": cov, "energy_ratio": ratio, "flag": flag})


def paired_weighted(p, va, vb, weight, block_days=None, seed=413):
    """Weighted mean over sites of each site's mean scaled difference, joint block bootstrap.
    ``weight`` maps roster j to a site weight (normalised over the panel's sites)."""
    d = (va - vb) / p.scale
    blocks = np.unique(p.block)
    nb, ns = len(blocks), p.sites.max() + 1
    cell = np.searchsorted(blocks, p.block) * ns + p.site
    s = np.bincount(cell, weights=d, minlength=nb * ns).reshape(nb, ns)[:, p.sites]
    n = np.bincount(cell, minlength=nb * ns).reshape(nb, ns)[:, p.sites]
    w = np.array([weight[j] for j in p.sites], float)
    w = w / w.sum()
    est = 100 * np.sum(w * s.sum(0) / n.sum(0))
    m = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=DRAWS)
    ss, nn = m @ s, m @ n
    ok = (nn > 0).all(axis=1)
    boot = 100 * (ss[ok] / nn[ok]) @ w
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        change=est,
        lo=lo,
        hi=hi,
        blocks=nb,
        draws=int(ok.sum()),
        sites_better=int((s.sum(0) / n.sum(0) < 0).sum()),
        sites=len(p.sites),
    )


def trust_weights(roster):
    t = roster.set_index("j").trust
    k = t.map(t.value_counts())
    return (1 / (k * t.nunique())).to_dict()


def benchmark(a, roster, subsets):
    rows = []
    tc = test_cases(1)
    f1 = OUT / "forecasts/d01"
    models = ["large_c32768_none", "lgb_long_refit", "lgb_long"]
    q = {m: np.load(f1 / f"{m}.npy") for m in models if (f1 / f"{m}.npy").exists()}
    pairs = [("large_c32768_none", b) for b in ("lgb_long_refit", "lgb_long") if b in q]

    def run(variant, cases, sel, **kw):
        p = Panel(cases[sel].reset_index(drop=True), a, roster, **kw)
        L = {m: p.losses(v[sel])["wis"] for m, v in q.items()}
        for x, y in pairs:
            r = (
                p.paired(L[x], L[y])
                if variant != "trust_equal"
                else paired_weighted(p, L[x], L[y], trust_weights(roster))
            )
            rows.append(
                dict(
                    estimand="benchmark",
                    variant=variant,
                    a=x,
                    b=y,
                    a_level=p.scaled(L[x]),
                    b_level=p.scaled(L[y]),
                    **r,
                )
            )

    everyone = np.ones(len(tc), bool)
    run("base", tc, everyone)
    run("zeros", tc, everyone, zeros=True)
    for name, js in subsets.items():
        run(name, tc, tc.j.isin(js).to_numpy())
    run("trust_equal", tc, everyone)
    run("block7", tc, everyone, block_days=7)
    run("block28", tc, everyone, block_days=28)

    # Receipt delay: forecasts on inputs/delay.parquet rows (eligible lead-1 test cases).
    fd = OUT / "forecasts/delay_d01"
    delayed = {m: fd / f"{m}.npy" for m in ("large_c32768_none", "lgb_calendar")}
    if all(f.exists() for f in delayed.values()) and (f1 / "lgb_calendar.npy").exists():
        dc = pd.read_parquet(OUT / "inputs/delay.parquet")
        key = (
            tc[["day", "j"]]
            .reset_index()
            .merge(dc[["day", "j"]].reset_index(), on=["day", "j"], suffixes=("", "_d"))
        )
        p = Panel(tc.loc[key["index"]].reset_index(drop=True), a, roster)
        und = {m: np.load(f1 / f"{m}.npy")[key["index"]] for m in delayed}
        dl = {m: np.load(f)[key["index_d"]] for m, f in delayed.items()}
        L = {f"{m}": p.losses(und[m])["wis"] for m in und}
        L.update({f"{m}_delay": p.losses(dl[m])["wis"] for m in dl})
        for x, y in [
            ("large_c32768_none_delay", "large_c32768_none"),
            ("lgb_calendar_delay", "lgb_calendar"),
            ("large_c32768_none", "lgb_calendar"),
            ("large_c32768_none_delay", "lgb_calendar_delay"),
        ]:
            rows.append(
                dict(
                    estimand="benchmark",
                    variant="delay",
                    a=x,
                    b=y,
                    a_level=p.scaled(L[x]),
                    b_level=p.scaled(L[y]),
                    **p.paired(L[x], L[y]),
                )
            )
    else:
        print("delay forecasts missing: skipped")
    return rows


def h1(a, roster, subsets):
    rows = []
    ev = events()
    confirm = ev.group.eq("holiday") & ev.split.eq("confirm")
    qa, qb = forecasts("large_c32768_none"), forecasts("large_c32768_flag")

    def run(variant, sel, panel=a, trust_equal=False):
        la = case_losses(qa, ev, panel, roster).wis
        lb = case_losses(qb, ev, panel, roster).wis
        d = (lb - la).where(confirm & sel)
        if not trust_equal:
            r = estimate(d.to_numpy(), ev)
        else:
            # average sites within trust on each date, then trusts: re-express as per-case
            # weights so that the date mean is the trust-equal mean
            t = ev.j.map(roster.set_index("j").trust)
            df = pd.DataFrame({"day": ev.day, "t": t, "d": d}).dropna()
            per = df.groupby(["day", "t"]).d.transform("mean")
            first = ~df.duplicated(["day", "t"])
            v = pd.Series(np.nan, index=ev.index)
            v.loc[df.index[first.to_numpy()]] = per[first].to_numpy()
            r = estimate(v.to_numpy(), ev)
        rows.append(
            dict(
                estimand="H1",
                variant=variant,
                a="large_c32768_flag",
                b="large_c32768_none",
                change=r["estimate"],
                lo=r["lo"],
                hi=r["hi"],
                lopo_min=r["lopo_min"],
                lopo_max=r["lopo_max"],
                dates=r["dates"],
                dates_better=r["dates_better"],
                cases=r["cases"],
            )
        )

    everyone = pd.Series(True, index=ev.index)
    run("base", everyone)
    run("zeros", everyone, panel={**a, "y": a["y0"]})
    for name, js in subsets.items():
        run(name, ev.j.isin(js))
    run("trust_equal", everyone, trust_equal=True)
    return rows


def main():
    DEST.mkdir(exist_ok=True)
    a, roster = load_panel()
    screen = eric_screen(a, roster)
    screen.to_csv(DEST / "eric_screen.csv", index=False)
    print(screen.flag.value_counts().to_dict())
    subsets = {"eric49": set(screen.j[screen.flag.eq("ok")]), "acute": set(roster.j[roster.acute])}
    rows = benchmark(a, roster, subsets) + h1(a, roster, subsets)
    t = pd.DataFrame(rows)
    t.to_csv(DEST / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
