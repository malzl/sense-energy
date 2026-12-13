"""H5  Night floor by site type.

Hypothesis (stated before the test): the share of night load in daytime load - mean import
02:00-04:00 local (all days) divided by mean import 10:00-16:00 local on weekdays that are not
bank holidays or in 24 Dec-1 Jan - differs by site type (inpatient sites with wards and
theatres run a higher floor), and rises with floor area, on-site generation (CHP) and the share
of cooled or mechanically ventilated floor (air handling that runs around the clock).

Cross-site tests: group means by site use with trust-bootstrap intervals (3,999 draws), and
slopes for each standard deviation of a factor (least squares, alone and together), whole-trust
bootstrap. Sites with whole supply and readings on at least 30% of half-hours.

Stability: weekly mean night import (02:00-04:00) of each site, log, with the site's own weekly
heating and cooling degrees removed; mean shifts found by binary segmentation (BIC-type
penalty, at least 8 weeks either side, steps of 10% or more). A step counts as night-only when
the weekday 10:00-16:00 import moved by less than half as much at the same date (8 weeks either
side). Null: the same detector on simulated AR(1) series with each site's own lag-one correlation and
spread (20 for each site), giving the number of steps expected without any real step (an
8-week block shuffle, run first, was dropped: it creates jumps at the block edges). Alternative measure: the night
ratio in the last against the first 12 months of each site's record (same calendar months).

Forecast check: across the main test sites, the night ratio against the site-scaled CRPS of
Chronos-3 Large (one day ahead).

Writes results/experiments/drivers/rhythm/h5_*.csv and h5_summary.json.
"""

import json

import common as c
import numpy as np
import pandas as pd

MIN_SEG = 8
MIN_STEP = np.log(1.10)


def site_ratios(panel):
    md = panel.date.dt.month * 100 + panel.date.dt.day
    xmas = (md >= 1224) | (md <= 101)
    wk = ~panel.weekend & ~panel.bank_holiday & ~xmas
    night = panel.groupby("site_code").floor_kw.mean()
    day = panel[wk].groupby("site_code").mid_kw.mean()
    nn = panel.groupby("site_code").floor_kw.count()
    dn = panel[wk].groupby("site_code").mid_kw.count()
    out = pd.DataFrame({"night_kw": night, "day_kw": day, "night_days": nn, "day_days": dn})
    out["ratio"] = out.night_kw / out.day_kw
    return out.reset_index()


def binseg(x, pen):
    """Mean-shift change points (indices where a new segment starts)."""
    n = len(x)
    cps = []

    def best_split(lo, hi):
        seg = x[lo:hi]
        m = len(seg)
        if m < 2 * MIN_SEG:
            return None, 0.0
        cs = np.cumsum(seg)
        cs2 = np.cumsum(seg**2)
        total = cs2[-1] - cs[-1] ** 2 / m
        k = np.arange(MIN_SEG, m - MIN_SEG + 1)
        left = cs2[k - 1] - cs[k - 1] ** 2 / k
        right = (cs2[-1] - cs2[k - 1]) - (cs[-1] - cs[k - 1]) ** 2 / (m - k)
        gain = total - left - right
        i = int(np.argmax(gain))
        return lo + int(k[i]), float(gain[i])

    stack = [(0, n)]
    while stack:
        lo, hi = stack.pop()
        k, gain = best_split(lo, hi)
        if k is None or gain <= pen:
            continue
        cps.append(k)
        stack += [(lo, k), (k, hi)]
    return sorted(cps)


def weekly_series(panel, sites):
    p = panel[panel.site_code.isin(sites)].copy()
    p["week"] = p.date.dt.to_period("W-SUN").dt.start_time
    md = p.date.dt.month * 100 + p.date.dt.day
    p["wk"] = ~p.weekend & ~p.bank_holiday & ~((md >= 1224) | (md <= 101))
    night = p.groupby(["site_code", "week"]).agg(
        night=("floor_kw", "mean"),
        n=("floor_kw", "count"),
        hdd=("hdd", "mean"),
        cdd=("cdd", "mean"),
    )
    day = p[p.wk].groupby(["site_code", "week"]).agg(day=("mid_kw", "mean"), dn=("mid_kw", "count"))
    w = night.join(day).reset_index()
    return w[(w.n >= 5) & (w.night > 0)]


def deseason(g, col):
    y = np.log(g[col].to_numpy())
    X = np.column_stack([np.ones(len(g)), g.hdd, g.cdd])
    ok = np.isfinite(y)
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return y - X @ beta


def detect(r):
    """Steps of the detector on a residual series: (index, size in log points)."""
    sigma = np.median(np.abs(np.diff(r))) / 0.6745 / np.sqrt(2)
    pen = 3 * sigma**2 * np.log(len(r))
    out = []
    for k in binseg(r, pen):
        step = r[k : k + MIN_SEG].mean() - r[k - MIN_SEG : k].mean()
        if abs(step) >= MIN_STEP:
            out.append((k, step))
    return out


def change_points(w, rng, sims=20):
    """Detected steps for each site, and the count expected without steps: AR(1) series with
    each site's own lag-one correlation and innovation spread (a real step inflates both, so
    the null count is conservative)."""
    rows, null = [], []
    for site, g in w.groupby("site_code"):
        g = g.sort_values("week").reset_index(drop=True)
        if len(g) < 4 * MIN_SEG:
            continue
        r = deseason(g, "night")
        dd = g.day.to_numpy()
        for k, step in detect(r):
            dstep = np.nan
            before, after = dd[k - MIN_SEG : k], dd[k : k + MIN_SEG]
            if np.isfinite(before).sum() >= 4 and np.isfinite(after).sum() >= 4:
                dstep = np.log(np.nanmean(after)) - np.log(np.nanmean(before))
            rows.append(dict(site_code=site, week=g.week[k], step=step, day_step=dstep))
        x = r - r.mean()
        phi = float(np.clip(np.corrcoef(x[1:], x[:-1])[0, 1], -0.99, 0.99))
        sd_e = float(np.std(x[1:] - phi * x[:-1]))
        counts, downs = [], []
        for _ in range(sims):
            e = rng.normal(0, sd_e, len(x))
            sim = np.empty(len(x))
            sim[0] = e[0] / np.sqrt(1 - phi**2)
            for i in range(1, len(x)):
                sim[i] = phi * sim[i - 1] + e[i]
            found = detect(sim)
            counts.append(len(found))
            downs.append(sum(1 for _, s in found if s < 0))
        null.append(
            dict(
                site_code=site,
                weeks=len(r),
                phi=phi,
                null_steps=np.mean(counts),
                null_down=np.mean(downs),
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(null)


def slope(frame, outcome, factor, controls=()):
    d = frame.dropna(subset=[outcome, factor, *controls]).reset_index(drop=True)

    def est(x):
        cols = [np.ones(len(x))]
        for f in (factor, *controls):
            v = x[f].to_numpy(float)
            cols.append((v - d[f].mean()) / d[f].std())
        beta, *_ = np.linalg.lstsq(np.column_stack(cols), x[outcome].to_numpy(float), rcond=None)
        return beta[1]

    lo, hi = c.trust_bootstrap(d, est)
    return dict(
        outcome=outcome,
        factor=factor,
        controls="+".join(controls) or "none",
        n=len(d),
        trusts=d.trust.nunique(),
        slope=est(d),
        lo=lo,
        hi=hi,
        sd=d[factor].std(),
    )


def main():
    panel = c.daily_panel()
    sites = c.site_table()
    kw = c.load_kw()
    cover = kw.notna().mean()
    keep = sites[sites.supply_ok & sites.site_code.map(cover).ge(0.3)].copy()
    panel = panel[panel.site_code.isin(keep.site_code)]
    ratios = site_ratios(panel)
    t = keep.merge(ratios, on="site_code")
    t["ratio_pct"] = 100 * t.ratio
    t["log_floor"] = np.log10(t.floor_m2.where(t.floor_m2 > 0))
    t["chp_num"] = t.is_chp.astype(float)
    t["inpatient"] = t["use"].isin(["acute inpatient", "community inpatient", "mental health"])
    t["inpatient_num"] = t.inpatient.astype(float)
    t["cooled_vent_pct"] = 100 * t.cooled_vent

    # Group means by use (and CHP)
    groups = []
    for use in c.USE_ORDER:
        for chp, label in ((False, "no CHP"), (True, "CHP"), (None, "all")):
            g = t[t["use"].eq(use)]
            if chp is not None:
                g = g[g.is_chp.eq(chp)]
            g = g.dropna(subset=["ratio_pct"]).reset_index(drop=True)
            if len(g) < 3:
                continue
            lo, hi = c.trust_bootstrap(g, lambda x: x.ratio_pct.mean())
            groups.append(
                dict(
                    use=use,
                    chp=label,
                    sites=len(g),
                    mean=g.ratio_pct.mean(),
                    median=g.ratio_pct.median(),
                    lo=lo,
                    hi=hi,
                )
            )
    groups = pd.DataFrame(groups)
    groups.to_csv(c.OUT / "h5_groups.csv", index=False)
    print(groups.round(1).to_string(), flush=True)

    # Differences inpatient - non-inpatient (no CHP) with trust bootstrap
    base = t[~t.is_chp & t["use"].ne("other or unknown")].dropna(subset=["ratio_pct"])
    base = base.reset_index(drop=True)

    def gap(x, a, b):
        return x[x["use"].eq(a)].ratio_pct.mean() - x[x["use"].eq(b)].ratio_pct.mean()

    diffs = []
    for a in ("acute inpatient", "community inpatient", "mental health"):
        lo, hi = c.trust_bootstrap(base, lambda x, a=a: gap(x, a, "non-inpatient"))
        diffs.append(dict(a=a, b="non-inpatient", diff=gap(base, a, "non-inpatient"), lo=lo, hi=hi))
    sub = t.dropna(subset=["ratio_pct"]).reset_index(drop=True)
    lo, hi = c.trust_bootstrap(
        sub, lambda x: x[x.is_chp].ratio_pct.mean() - x[~x.is_chp].ratio_pct.mean()
    )
    diffs.append(
        dict(
            a="CHP",
            b="no CHP",
            diff=sub[sub.is_chp].ratio_pct.mean() - sub[~sub.is_chp].ratio_pct.mean(),
            lo=lo,
            hi=hi,
        )
    )
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(c.OUT / "h5_differences.csv", index=False)
    print(diffs.round(1).to_string(), flush=True)

    # Slopes for each standard deviation
    nochp = t[~t.is_chp].reset_index(drop=True)
    tests = [
        slope(t, "ratio_pct", "log_floor"),
        slope(t, "ratio_pct", "cooled_vent_pct"),
        slope(t, "ratio_pct", "chp_num"),
        slope(nochp, "ratio_pct", "log_floor"),
        slope(nochp, "ratio_pct", "cooled_vent_pct"),
        slope(nochp, "ratio_pct", "log_floor", ("inpatient_num",)),
        slope(nochp, "ratio_pct", "cooled_vent_pct", ("inpatient_num", "log_floor")),
        slope(nochp, "ratio_pct", "inpatient_num", ("log_floor", "cooled_vent_pct")),
    ]
    for tt, label in zip(tests, ["all"] * 3 + ["no CHP"] * 5, strict=True):
        tt["sites"] = label
    tests = pd.DataFrame(tests)
    tests.to_csv(c.OUT / "h5_slopes.csv", index=False)
    print(tests.round(2).to_string(), flush=True)

    # Stability and change points
    rng = np.random.default_rng(c.SEED)
    w = weekly_series(panel, t.site_code)
    steps, plc = change_points(w, rng)
    if len(steps):
        steps["direction"] = np.where(steps.step < 0, "down", "up")
        steps["night_only"] = steps.day_step.abs() < 0.5 * steps.step.abs()
    steps.to_csv(c.OUT / "h5_change_points.csv", index=False)
    plc.to_csv(c.OUT / "h5_change_null.csv", index=False)

    # Alternative: last against first 12 months, same months
    panel = panel.assign(month=panel.date.dt.month)
    drift = []
    for site, g in panel.groupby("site_code"):
        g = g.dropna(subset=["floor_kw"])
        if g.date.max() - g.date.min() < pd.Timedelta(days=730):
            continue
        first = g[g.date < g.date.min() + pd.Timedelta(days=365)]
        last = g[g.date > g.date.max() - pd.Timedelta(days=365)]
        months = sorted(set(first.month) & set(last.month))
        if len(months) < 10:
            continue

        def ratio(x, months=months):
            x = x[x.month.isin(months)]
            md = x.date.dt.month * 100 + x.date.dt.day
            wk = ~x.weekend & ~x.bank_holiday & ~((md >= 1224) | (md <= 101))
            return x.floor_kw.mean() / x[wk].mid_kw.mean(), x.floor_kw.mean()

        r0, n0 = ratio(first)
        r1, n1 = ratio(last)
        drift.append(
            dict(
                site_code=site,
                ratio_first=100 * r0,
                ratio_last=100 * r1,
                night_change_pct=100 * (n1 / n0 - 1),
            )
        )
    drift = pd.DataFrame(drift)
    drift = drift.merge(t[["site_code", "trust", "use", "is_chp"]], on="site_code")
    drift["ratio_change"] = drift.ratio_last - drift.ratio_first
    for tag in ("2023_24", "2025_26"):
        drift[f"led_{tag}"] = drift.site_code.map(t.set_index("site_code")[f"led_{tag}"])
    drift["led_change"] = drift.led_2025_26 - drift.led_2023_24
    drift.to_csv(c.OUT / "h5_drift.csv", index=False)
    d_lo_hi = c.trust_bootstrap(
        drift,
        lambda x: [
            x.ratio_change.mean(),
            x.night_change_pct.median(),
            (x.night_change_pct <= -10).mean(),
        ],
    )
    led = slope(drift.dropna(subset=["led_change"]), "night_change_pct", "led_change")

    # Forecast check: night ratio against site-scaled CRPS (main test sites)
    days = pd.read_parquet(c.SITE_FACTORS / "site_days.parquet")
    tot = days.groupby("site")[["crps", "y"]].sum()
    ncrps = 100 * tot.crps / tot.y
    t["ncrps"] = t.site_code.map(ncrps)
    fc = slope(t.dropna(subset=["ncrps"]), "ncrps", "ratio_pct")
    fc_ctrl = slope(t.dropna(subset=["ncrps"]), "ncrps", "ratio_pct", ("chp_num",))
    t.to_csv(c.OUT / "h5_sites.csv", index=False)

    n_sites_cp = int(plc.site_code.nunique())
    summary = dict(
        sites=int(len(t)),
        sites_by_use=t["use"].value_counts().to_dict(),
        ratio_median=float(t.ratio_pct.median()),
        groups=groups.to_dict(orient="records"),
        differences=diffs.to_dict(orient="records"),
        slopes=tests.to_dict(orient="records"),
        change_sites=n_sites_cp,
        steps=int(len(steps)),
        steps_down=int((steps.step < 0).sum()) if len(steps) else 0,
        steps_up=int((steps.step > 0).sum()) if len(steps) else 0,
        steps_down_night_only=int(((steps.step < 0) & steps.night_only).sum()) if len(steps) else 0,
        sites_with_down_step=int(steps[steps.step < 0].site_code.nunique()) if len(steps) else 0,
        sites_with_any_step=int(steps.site_code.nunique()) if len(steps) else 0,
        null_steps_expected=float(plc.null_steps.sum()),
        null_down_expected=float(plc.null_down.sum()),
        median_phi=float(plc.phi.median()),
        drift_sites=int(len(drift)),
        drift_ratio_change_mean=float(drift.ratio_change.mean()),
        drift_ratio_change_mean_ci=d_lo_hi[:, 0].tolist(),
        drift_night_change_median=float(drift.night_change_pct.median()),
        drift_night_change_median_ci=d_lo_hi[:, 1].tolist(),
        drift_share_down_10=float((drift.night_change_pct <= -10).mean()),
        drift_share_down_10_ci=d_lo_hi[:, 2].tolist(),
        led=led,
        forecast=fc,
        forecast_chp_held=fc_ctrl,
    )
    (c.OUT / "h5_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("groups", "slopes")},
            default=float,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
