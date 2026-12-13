"""Advance-information tests H1-H4 of the v2 protocol (project environment, CPU, minutes).

    .venv/bin/python code/scripts/hospital_forecast_v2/advance.py

H1  Holiday flag, confirmatory: Chronos-3 Large with all available history up to 32,768 slots,
    arm B (history + flag) minus arm A (history only) on the 22 never-examined weekday bank
    holidays (split confirm); the seven test-year holidays reported as development.
H2  Ordinary-day cost: B - A on all non-holiday test-year days at lead 1; the switch policy
    (B on bank holidays, A otherwise) against A and B on every test day.
H3  History interaction on holidays with >= 32,768 slots of history: (B - A) at 32,768 minus
    (B - A) at 672 and 8,192 slots; label masking (flags older than 672 slots removed); Chronos-2.
H4  Working-week modifier: site holiday gain (A - B) against the pre-issue weekday-weekend
    daytime contrast (12 weeks before the issue, holidays excluded, 08:00-18:00); slope, and
    leave-one-trust-out prediction error against a constant gain.
Writes results/experiments/hospital_forecast_v2/advance/*.csv and summary.json.
"""

import json

import numpy as np
import pandas as pd
from common import OUT, load_panel
from event_scores import case_losses, date_means, estimate, events, forecasts
from score import Panel, test_cases

DEST = OUT / "advance"


def have(name, lead=1):
    return (OUT / "forecasts" / f"events_d{lead:02d}" / f"{name}.npy").exists()


def contrast(c, a, j_last):
    """1 - weekend/weekday daytime mean import over the 12 weeks before each issue."""
    out = np.full(len(c), np.nan)
    hol = a["holiday"] > 0
    day_slot = (a["slot"] >= 16) & (a["slot"] < 36)
    weekend = a["weekday"] >= 5
    for i, (j, last) in enumerate(j_last):
        rows = np.arange(last - 12 * 336 + 1, last + 1)
        rows = rows[rows >= 0]
        v = a["y"][rows, j]
        sel = day_slot[rows] & ~hol[rows] & np.isfinite(v)
        we = v[sel & weekend[rows]]
        wd = v[sel & ~weekend[rows]]
        if len(we) >= 40 and len(wd) >= 100 and np.mean(wd) > 0:
            out[i] = 1 - np.mean(we) / np.mean(wd)
    return out


def main():
    DEST.mkdir(exist_ok=True)
    a, roster = load_panel()
    ev = events()
    L = {}
    for name in [
        "large_c32768_none",
        "large_c32768_flag",
        "large_c32768_flag14",
        "large_c8192_none",
        "large_c8192_flag",
        "large_c672_none",
        "large_c672_flag",
        "chronos2_c8192_none",
        "chronos2_c8192_flag",
        "chronos2_c672_none",
        "chronos2_c672_flag",
        "base_c32768_none",
        "base_c32768_flag",
    ]:
        if have(name):
            L[name] = case_losses(forecasts(name), ev, a, roster)
    summary, rows = {}, []

    def add(label, test, group, split, x, y, extra=None):
        sel = ev.group.eq(group) & (ev.split.eq(split) if split != "all" else True)
        if extra is not None:
            sel &= extra
        d = (L[x].wis - L[y].wis).where(sel)
        r = estimate(d.to_numpy(), ev)
        r.update(
            test=test,
            label=label,
            group=group,
            split=split,
            a=x,
            b=y,
            a_level=date_means(L[x].wis.where(sel).to_numpy(), ev).v.mean(),
            b_level=date_means(L[y].wis.where(sel).to_numpy(), ev).v.mean(),
            a_bias=date_means(L[x].bias.where(sel).to_numpy(), ev).v.mean(),
            b_bias=date_means(L[y].bias.where(sel).to_numpy(), ev).v.mean(),
        )
        rows.append(r)
        return r

    A, B = "large_c32768_none", "large_c32768_flag"
    # H1 confirmatory and development, plus the day after and placebo days.
    for split in ["confirm", "dev", "all"]:
        for group in ["holiday", "after", "placebo"]:
            add("flag", "H1", group, split, B, A)
    summary["H1_primary"] = [
        r for r in rows if r["test"] == "H1" and r["group"] == "holiday" and r["split"] == "confirm"
    ][0]
    # Per-date table for the figure.
    per = []
    for name in [A, B]:
        d = date_means(L[name].wis.where(ev.group.eq("holiday")).to_numpy(), ev)
        d["arm"] = name
        per.append(d)
    pd.concat(per).to_csv(DEST / "holiday_dates.csv", index=False)
    # H3: interaction on full-history holiday cases.
    full = ev.history.ge(32768)
    for ctx in (672, 8192, 32768):
        x, y = f"large_c{ctx}_flag", f"large_c{ctx}_none"
        if x in L and y in L:
            add(f"flag at {ctx}", "H3", "holiday", "all", x, y, full)
    if all(k in L for k in ["large_c672_flag", "large_c672_none"]):
        g32 = L[B].wis - L[A].wis
        for ctx in (672, 8192):
            gc = L[f"large_c{ctx}_flag"].wis - L[f"large_c{ctx}_none"].wis
            d = (g32 - gc).where(ev.group.eq("holiday") & full)
            r = estimate(d.to_numpy(), ev)
            r.update(
                test="H3",
                label=f"interaction 32768 vs {ctx}",
                group="holiday",
                split="all",
                a="gain@32768",
                b=f"gain@{ctx}",
            )
            rows.append(r)
    if "large_c32768_flag14" in L:
        add("older labels removed", "H3", "holiday", "all", "large_c32768_flag14", B, full)
        add("older labels removed", "H3", "holiday", "all", "large_c32768_flag14", B)
    for ctx in (672, 8192):
        x, y = f"chronos2_c{ctx}_flag", f"chronos2_c{ctx}_none"
        if x in L and y in L:
            add(f"Chronos-2 flag at {ctx}", "H3", "holiday", "all", x, y)
    if "base_c32768_flag" in L:
        add("Base flag", "H3", "holiday", "all", "base_c32768_flag", "base_c32768_none")
    # Labelled examples: gain by the number of earlier weekday bank holidays inside each arm's
    # history window (exploratory dose-response; the window starts at the later of the context
    # limit and the site's first original reading).
    start_of = np.argmax(np.isfinite(a["y"]), axis=0)
    hol_start = np.flatnonzero((a["holiday"] > 0) & (a["slot"] == 0))
    dose = []
    hcases = ev.group.eq("holiday")
    for fam, ctx, label in [
        ("large", 672, "visible"),
        ("large", 8192, "visible"),
        ("large", 32768, "visible"),
        ("large", 32768, "flag14"),
        ("chronos2", 672, "visible"),
        ("chronos2", 8192, "visible"),
        ("base", 32768, "visible"),
    ]:
        x = f"{fam}_c{ctx}_flag14" if label == "flag14" else f"{fam}_c{ctx}_flag"
        y_ = f"{fam}_c{ctx}_none"
        if x not in L or y_ not in L:
            continue
        lo_row = np.maximum(ev["last"].to_numpy() - ctx + 1, start_of[ev.j.to_numpy()])
        if label == "flag14":
            lo_row = np.maximum(ev["last"].to_numpy() - 671, lo_row)
        n_seen = np.array(
            [
                ((hol_start >= lo) & (hol_start + 47 <= h)).sum()
                for lo, h in zip(lo_row, ev["last"].to_numpy(), strict=False)
            ]
        )
        d = pd.DataFrame(
            {
                "n": np.minimum(n_seen, 12),
                "gain": L[x].wis - L[y_].wis,
                "day": ev.day,
                "period": ev.period,
            }
        )[hcases]
        for n, g in d.groupby("n"):
            r = estimate(g.gain.where(g.index.isin(g.index)).reindex(ev.index).to_numpy(), ev)
            dose.append(dict(arm=x, labelled_holidays_seen=str(int(n)), **r))
        for name, sel in [("0", d.n.eq(0)), (">=1", d.n.ge(1))]:
            if sel.sum():
                r = estimate(d.gain[sel].reindex(ev.index).to_numpy(), ev)
                dose.append(dict(arm=x, labelled_holidays_seen=name, pooled=True, **r))
    pd.DataFrame(dose).to_csv(DEST / "labelled_dose.csv", index=False)
    # H4: modifier.
    hc = ev[ev.group.eq("holiday")].copy()
    hc["gain"] = (L[A].wis - L[B].wis)[hc.index]
    hc["contrast"] = contrast(hc, a, zip(hc.j, hc["last"], strict=False))
    hc["trust"] = roster.set_index("j").trust.reindex(hc.j).to_numpy()
    hc = hc.dropna(subset=["gain", "contrast"])
    X = np.c_[np.ones(len(hc)), hc.contrast]
    beta = np.linalg.lstsq(X, hc.gain, rcond=None)[0]
    rng = np.random.default_rng(413)
    periods = hc.period.unique()
    boots = []
    for _ in range(3999):
        pick = rng.choice(periods, len(periods))
        s = pd.concat([hc[hc.period.eq(p)] for p in pick])
        boots.append(np.linalg.lstsq(np.c_[np.ones(len(s)), s.contrast], s.gain, rcond=None)[0][1])
    err_mod, err_const = [], []
    for t in hc.trust.unique():
        tr, te = hc[hc.trust.ne(t)], hc[hc.trust.eq(t)]
        b = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr.contrast], tr.gain, rcond=None)[0]
        err_mod.append(((te.gain - (b[0] + b[1] * te.contrast)) ** 2).mean())
        err_const.append(((te.gain - tr.gain.mean()) ** 2).mean())
    site = hc.groupby("j")[["gain", "contrast"]].mean()
    summary["H4"] = dict(
        slope=float(beta[1]),
        intercept=float(beta[0]),
        slope_lo=float(np.quantile(boots, 0.025)),
        slope_hi=float(np.quantile(boots, 0.975)),
        cases=len(hc),
        sites=int(hc.j.nunique()),
        trusts=int(hc.trust.nunique()),
        lotO_mse_modifier=float(np.mean(err_mod)),
        lotO_mse_constant=float(np.mean(err_const)),
        trusts_better=int(np.sum(np.array(err_mod) < np.array(err_const))),
        site_spearman=float(site.gain.corr(site.contrast, method="spearman")),
    )
    hc[["day", "j", "split", "period", "gain", "contrast", "trust"]].drop(columns="trust").to_csv(
        DEST / "modifier_cases.csv", index=False
    )
    site.to_csv(DEST / "modifier_sites.csv")
    # H2: ordinary-day cost and switch policy on the dense test year (lead 1).
    f1 = OUT / "forecasts/d01"
    if (f1 / f"{A}.npy").exists() and (f1 / f"{B}.npy").exists():
        tc = test_cases(1)
        qa, qb = np.load(f1 / f"{A}.npy"), np.load(f1 / f"{B}.npy")
        hol = tc.holiday.to_numpy()
        switch = np.where(hol[:, None, None], qb, qa)
        out = {}
        for name, mask in {"ordinary": ~hol, "holiday": hol, "all": np.ones(len(tc), bool)}.items():
            p = Panel(tc[mask].reset_index(drop=True), a, roster)
            la, lb, ls = (p.losses(q[mask])["wis"] for q in (qa, qb, switch))
            out[name] = dict(
                flag_minus_history=p.paired(lb, la),
                switch_minus_history=p.paired(ls, la),
                switch_minus_flag=p.paired(ls, lb),
                history=p.scaled(la),
                flag=p.scaled(lb),
                switch=p.scaled(ls),
            )
        summary["H2"] = out
        # Other benchmark models on the seven test-year holidays (development).
        p = Panel(tc[hol].reset_index(drop=True), a, roster)
        dev = {}
        for f in sorted(f1.glob("*.npy")):
            q = np.load(f)
            if len(q) == len(tc):
                dev[f.stem] = p.scaled(p.losses(q[hol])["wis"])
        summary["dev_holidays_benchmark"] = dev
    pd.DataFrame(rows).to_csv(DEST / "contrasts.csv", index=False)
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    with pd.option_context("display.width", 220):
        print(
            pd.DataFrame(rows)[
                [
                    "test",
                    "label",
                    "group",
                    "split",
                    "estimate",
                    "lo",
                    "hi",
                    "lopo_min",
                    "lopo_max",
                    "dates",
                    "dates_better",
                    "cases",
                    "a_level",
                    "b_level",
                    "a_bias",
                    "b_bias",
                ]
            ]
            .round(2)
            .to_string()
        )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "H1_primary"}, indent=1, default=float
        )[:3000]
    )


if __name__ == "__main__":
    main()
