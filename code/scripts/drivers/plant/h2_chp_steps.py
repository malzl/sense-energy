"""H2 CHP outages: multi-day step increases in grid import at CHP sites.

Hypothesis (stated before the test): when a CHP plant stops, the site's import rises for
several days by about the plant's electrical output (ERIC 2024/25 CHP electrical capacity), and
such steps are much rarer at sites without CHP (placebo). The Chronos-3 Large foundation model
(683 days of history) misses the first one or two days of a step more than the later days,
because its history does not yet contain the step.

Detector (one rule for all sites, fixed before looking at the forecasts):
1. daily mean import (kW) of the weather_causal panel; bank holidays and 24 Dec - 2 Jan removed;
2. weekday pattern removed (site x weekday median ratio over the whole record);
3. baseline: centred rolling 25th percentile over 43 days (the plant-on state at a CHP site);
4. step day: import above the baseline by at least the threshold; a step event is a run of at
   least two consecutive step days (single days are not counted).
Thresholds: (i) absolute, half the CHP's 2024/25 electrical capacity (CHP sites with a
plausible capacity); (ii) relative, 25% of the baseline, applied to CHP and non-CHP sites alike
(the placebo comparison). Event rates: events for each site-year; 95% intervals from 3,999
draws of whole trusts.

Forecast check: scored test rows of the native Chronos-3 Large archive at leads 1 and 2 at CHP
sites; each site-day is labelled by its day number inside a step event (1, 2, 3 or later) or
"no step". Error: 100 x sum(reading - median) / sum(reading) over the day; above zero, the
forecast was too low. Second confirmation: the same comparison for the day after a step ends
(the forecast should then be too high), lead 2 against lead 1, the absolute daily error, the
80% interval coverage and the share of the absolute error (kWh) on step days 1 and 2.

One site's two meters carry identical readings and the processed panel sums them (an open data
issue, not fixed in the data); its kW are halved here (DOUBLED) so that steps compare with the
CHP capacity and kWh shares are not doubled.

Writes h2_step_events.csv, h2_step_rates.csv, h2_step_forecast.csv,
h2_step_forecast_summary.csv, h2_step_example_daily.csv, h2_step_example_day.csv and the
"h2_steps" block of summary.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    classification,
    daily_panel,
    ensure_out,
    native_errors,
    trust_bootstrap,
    trust_of,
    update_summary,
)

DOUBLED = {"RKB01"}
WINDOW = 43
QUANTILE = 0.25
REL = 0.25
ABS_SHARE = 0.5
MIN_RUN = 2
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring"}
SEASON |= {6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def adjusted(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["site_code", "date", "kw", "holiday", "christmas"]].copy()
    # one site's two meters carry identical readings and the processed panel sums them (open
    # data issue, not fixed in the data); halve it here so kW compare with the CHP capacity
    d.loc[d.site_code.isin(DOUBLED), "kw"] *= 0.5
    xmas = (d.date.dt.month == 12) & (d.date.dt.day >= 24) | (d.date.dt.month == 1) & (
        d.date.dt.day <= 2
    )
    d = d[(d.holiday == 0) & ~xmas & (d.kw > 0)].copy()
    d["dow"] = d.date.dt.dayofweek
    med = d.groupby("site_code").kw.transform("median")
    wd = d.groupby(["site_code", "dow"]).kw.transform("median") / med
    d["kw_adj"] = d.kw / wd
    d["wd_factor"] = wd
    return d


def detect(d: pd.DataFrame, thresholds: pd.Series | None, rel: float | None) -> pd.DataFrame:
    """Step events for each site. ``thresholds``: kW threshold for each site (absolute rule);
    ``rel``: share of the baseline (relative rule)."""
    events, days = [], []
    for site, g in d.groupby("site_code"):
        s = g.set_index("date").kw_adj
        full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
        base = full.rolling(WINDOW, center=True, min_periods=21).quantile(QUANTILE)
        step = full - base
        if thresholds is not None:
            if site not in thresholds.index or not np.isfinite(thresholds[site]):
                continue
            thr = thresholds[site]
            flag = step >= thr
        else:
            flag = step >= rel * base
        flag = flag & full.notna()
        run_id = (flag != flag.shift()).cumsum()
        for _, r in flag[flag].groupby(run_id[flag]):
            if len(r) < MIN_RUN:
                continue
            idx = r.index
            events.append(
                {
                    "site_code": site,
                    "start": idx[0],
                    "end": idx[-1],
                    "days": len(idx),
                    "step_kw": float(step.loc[idx].mean()),
                    "baseline_kw": float(base.loc[idx].mean()),
                    "season": SEASON[idx[0].month],
                }
            )
            for i, day in enumerate(idx):
                days.append({"site_code": site, "date": day, "day_in_step": i + 1})
            after = idx[-1] + pd.Timedelta(days=1)  # first day back below the threshold
            days.append({"site_code": site, "date": after, "day_in_step": -1})
    return pd.DataFrame(events), pd.DataFrame(days)


def example(d, ev_abs, cap, g, out) -> None:
    """One test-year step at a forecast-panel CHP site with a scored first day at lead 1, for
    the explainer: the step whose first-day error is closest to the median first-day error
    (a typical case, not the worst). Daily series with baseline and threshold, and the
    half-hourly reading and Chronos-3 Large forecast of the first day. No site code is saved."""
    first = g[(g.lead == 1) & (g.day_in_step == 1)][["site", "day", "err_pct"]]
    cand = ev_abs.merge(first, left_on=["site_code", "start"], right_on=["site", "day"])
    if cand.empty:
        return
    gap = (cand.err_pct - cand.err_pct.median()).abs()
    ev = cand.loc[gap.sort_values(kind="stable").index[0]]
    site = ev.site_code
    s = d[d.site_code == site].set_index("date").kw_adj
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
    base = full.rolling(WINDOW, center=True, min_periods=21).quantile(QUANTILE)
    lo, hi = ev.start - pd.Timedelta(days=40), ev.end + pd.Timedelta(days=40)
    daily = pd.DataFrame(
        {
            "date": full.loc[lo:hi].index,
            "kw": full.loc[lo:hi].to_numpy(),
            "baseline_kw": base.loc[lo:hi].to_numpy(),
            "threshold_kw": (base.loc[lo:hi] + ABS_SHARE * cap[site]).to_numpy(),
        }
    )
    daily["in_step"] = daily.date.between(ev.start, ev.end)
    daily["capacity_kw"] = cap[site]
    daily.to_csv(out / "h2_step_example_daily.csv", index=False)
    e = native_errors(1)
    e = e[(e.site == site) & (e.day == ev.start)]
    half = pd.DataFrame(
        {
            "hour": e.hour,
            "reading_kw": 2 * e.y,
            "median_kw": 2 * e.med,
            "q10_kw": 2 * e.q10,
            "q90_kw": 2 * e.q90,
        }
    )
    half["date"] = ev.start
    half.to_csv(out / "h2_step_example_day.csv", index=False)


def site_years(d: pd.DataFrame) -> pd.Series:
    return d.groupby("site_code").date.nunique() / 365.25


def rates(events: pd.DataFrame, d: pd.DataFrame, sites: list[str]) -> pd.DataFrame:
    yrs = site_years(d).reindex(sites)
    n = events.groupby("site_code").size().reindex(sites).fillna(0) if len(events) else 0 * yrs
    days = (
        events.groupby("site_code").days.sum().reindex(sites).fillna(0) if len(events) else 0 * yrs
    )
    return pd.DataFrame({"events": n, "step_days": days, "years": yrs})


def run() -> dict:
    out = ensure_out()
    df, chp, non = daily_panel()
    trust = trust_of()
    cl = classification()
    d = adjusted(df)

    # (i) absolute rule at CHP sites with a plausible 2024/25 capacity
    cap = cl.loc[cl.plausible.fillna(False).astype(bool), "chp_elec_kw"]
    cap = cap[cap >= 100]
    ev_abs, days_abs = detect(d[d.site_code.isin(cap.index)], ABS_SHARE * cap, None)
    ev_abs["rule"] = "absolute"
    ev_abs["chp_elec_kw"] = ev_abs.site_code.map(cap)
    ev_abs["step_to_capacity"] = ev_abs.step_kw / ev_abs.chp_elec_kw

    # (ii) relative rule at all sites
    ev_rel, days_rel = detect(d, None, REL)
    ev_rel["rule"] = "relative"
    ev_rel["chp"] = ev_rel.site_code.isin(chp)
    ev_rel["chp_elec_kw"] = ev_rel.site_code.map(cl.chp_elec_kw)
    ev_rel["step_to_capacity"] = ev_rel.step_kw / ev_rel.chp_elec_kw
    events = pd.concat([ev_abs, ev_rel], ignore_index=True)
    events["trust"] = events.site_code.map(trust)
    events.drop(columns="trust").to_csv(out / "h2_step_events.csv", index=False)

    r = rates(ev_rel, d, chp + non)
    r["chp"] = r.index.isin(chp)
    r["trust"] = r.index.map(trust)
    r = r.reset_index()
    r[["site_code", "events", "step_days", "years", "chp"]].to_csv(
        out / "h2_step_rates.csv", index=False
    )

    def rate(frame, who):
        f = frame[frame.chp == who]
        return f.events.sum() / f.years.sum()

    def ratio(frame):
        a, b = rate(frame, True), rate(frame, False)
        return a / b if b > 0 else np.nan

    # placebo sensitivity: inpatient sites without CHP only, and a 40% threshold
    inpatient = set(df.loc[df.group == "inpatient", "site_code"])
    r_in = r[r.chp | r.site_code.isin(inpatient)]
    ev40, _ = detect(d, None, 0.40)
    r40 = rates(ev40, d, chp + non)
    r40["chp"] = r40.index.isin(chp)
    r40["trust"] = r40.index.map(trust)
    sens = {
        "inpatient_non_chp_sites": int((~r_in.chp).sum()),
        "rate_ratio_inpatient": trust_bootstrap(r_in, ratio),
        "non_chp_rate_inpatient": trust_bootstrap(r_in, lambda f: rate(f, False)),
        "rate_ratio_40pct": trust_bootstrap(r40.reset_index(), ratio),
        "chp_rate_40pct": trust_bootstrap(r40.reset_index(), lambda f: rate(f, True)),
        "non_chp_rate_40pct": trust_bootstrap(r40.reset_index(), lambda f: rate(f, False)),
    }

    chp_rate = trust_bootstrap(r, lambda f: rate(f, True))
    non_rate = trust_bootstrap(r, lambda f: rate(f, False))
    rr = trust_bootstrap(r, ratio)

    def share(frame, col):
        f = frame[frame.chp == (col == "chp")]
        return f.step_days.sum() / (365.25 * f.years.sum())

    abs_rate = len(ev_abs) / site_years(d).reindex(cap.index).sum()

    # forecast check at CHP sites in the forecast panel
    lab = days_abs.rename(columns={"site_code": "site", "date": "day"})
    lab = lab.sort_values("day_in_step").drop_duplicates(["site", "day"], keep="last")
    rows = []
    for lead in (1, 2):
        e = native_errors(lead)
        e = e[e.site.isin(chp)]
        e["inside"] = (e.y >= e.q10) & (e.y <= e.q90)
        g = e.groupby(["site", "day"], as_index=False).agg(
            y=("y", "sum"), med=("med", "sum"), n=("y", "size"), cover80=("inside", "mean")
        )
        g["lead"] = lead
        rows.append(g)
    g = pd.concat(rows, ignore_index=True)
    g = g[g.n >= 40]
    g["err_pct"] = 100 * (g.y - g.med) / g.y
    g["abs_pct"] = g.err_pct.abs()
    g = g.merge(lab, on=["site", "day"], how="left")
    g["day_in_step"] = g.day_in_step.fillna(0).astype(int)
    g["stage"] = np.select(
        [g.day_in_step == 0, g.day_in_step == -1, g.day_in_step <= 2],
        ["no step", "day after", "days 1-2"],
        default="day 3 or later",
    )
    g["trust"] = g.site.map(trust)
    g.drop(columns="trust").to_csv(out / "h2_step_forecast.csv", index=False)
    example(d, ev_abs, cap, g, out)

    def mean_of(stage, col="err_pct", lead=None):
        def f(frame):
            m = frame.stage == stage
            if lead is not None:
                m &= frame.lead == lead
            return frame.loc[m, col].mean() if m.any() else np.nan

        return f

    def diff(a, b, col="err_pct"):
        def f(frame):
            x = frame.loc[frame.stage == a, col]
            y = frame.loc[frame.stage == b, col]
            return x.mean() - y.mean() if len(x) and len(y) else np.nan

        return f

    # share of the absolute error (kWh) at CHP sites, and in the whole panel, on step days 1-2
    for lead in (1, 2):
        e = native_errors(lead)
        e["abs_kwh"] = (e.y - e.med).abs() * np.where(e.site.isin(DOUBLED), 0.5, 1.0)
        tot = e.abs_kwh.sum()
        ec = e[e.site.isin(chp)]
        early = g[(g.lead == lead) & (g.stage == "days 1-2")][["site", "day"]]
        ee = ec.merge(early, on=["site", "day"])
        g.attrs[f"share_lead{lead}"] = {
            "chp_sites_error_share_days_1_2": float(ee.abs_kwh.sum() / ec.abs_kwh.sum()),
            "chp_sites_row_share_days_1_2": float(len(ee) / len(ec)),
            "panel_error_share_days_1_2": float(ee.abs_kwh.sum() / tot),
            "panel_error_share_chp_sites": float(ec.abs_kwh.sum() / tot),
        }

    # table for the figure: mean error by lead and day class, whole-trust intervals
    g["cls"] = np.select(
        [g.day_in_step == 0, g.day_in_step == -1, g.day_in_step == 1, g.day_in_step == 2],
        ["no step", "day after", "day 1", "day 2"],
        default="day 3 or later",
    )
    tab = []
    for lead in (1, 2):
        gl = g[g.lead == lead]
        for cls in ("no step", "day 1", "day 2", "day 3 or later", "day after"):

            def m_(frame, c_=cls):
                v = frame.loc[frame.cls == c_, "err_pct"]
                return v.mean() if len(v) else np.nan

            est, lo, hi, _ = trust_bootstrap(gl, m_)
            part = gl[gl.cls == cls]
            tab.append(
                {
                    "lead": lead,
                    "class": cls,
                    "mean": est,
                    "lo": lo,
                    "hi": hi,
                    "site_days": len(part),
                    "sites": part.site.nunique(),
                }
            )
    pd.DataFrame(tab).to_csv(out / "h2_step_forecast_summary.csv", index=False)

    counts = g.groupby(["lead", "stage"]).size().unstack(fill_value=0).to_dict(orient="index")
    fc = {
        "scored_site_days": int(len(g)),
        "counts": {int(k): {s: int(v) for s, v in c.items()} for k, c in counts.items()},
        "sites_in_panel": int(g.site.nunique()),
        "sites_with_step_days": int(g[g.stage.isin(["days 1-2", "day 3 or later"])].site.nunique()),
    }
    for stage in ("no step", "days 1-2", "day 3 or later", "day after"):
        key = stage.replace(" ", "_").replace("-", "_")
        fc[f"err_{key}"] = trust_bootstrap(g, mean_of(stage))
        fc[f"abs_{key}"] = trust_bootstrap(g, mean_of(stage, "abs_pct"))
    for lead in (1, 2):
        gl = g[g.lead == lead]
        for day in (1, 2):

            def one(frame, day_=day):
                m = (frame.day_in_step == day_) & (frame.stage == "days 1-2")
                return frame.loc[m, "err_pct"].mean() if m.any() else np.nan

            fc[f"err_lead{lead}_day{day}"] = trust_bootstrap(gl, one)
        fc[f"err_lead{lead}_late"] = trust_bootstrap(gl, mean_of("day 3 or later"))
        fc[f"early_minus_late_lead{lead}"] = trust_bootstrap(gl, diff("days 1-2", "day 3 or later"))
    fc["early_minus_late"] = trust_bootstrap(g, diff("days 1-2", "day 3 or later"))
    for stage in ("no step", "days 1-2", "day 3 or later"):
        key = stage.replace(" ", "_").replace("-", "_")
        fc[f"cover80_{key}"] = trust_bootstrap(g, mean_of(stage, "cover80"))
    fc["sites_without_duplicate_meter"] = trust_bootstrap(
        g[~g.site.isin(DOUBLED)], diff("days 1-2", "day 3 or later")
    )
    for lead in (1, 2):
        fc[f"error_share_lead{lead}"] = g.attrs[f"share_lead{lead}"]
    fc["early_minus_late_abs"] = trust_bootstrap(g, diff("days 1-2", "day 3 or later", "abs_pct"))
    fc["early_minus_none"] = trust_bootstrap(g, diff("days 1-2", "no step"))
    fc["after_minus_none"] = trust_bootstrap(g, diff("day after", "no step"))

    summary = {
        "absolute_rule": {
            "sites": int(len(cap)),
            "events": int(len(ev_abs)),
            "events_per_site_year": float(abs_rate),
            "median_days": float(ev_abs.days.median()),
            "share_7_days_or_more": float((ev_abs.days >= 7).mean()),
            "median_step_kw": float(ev_abs.step_kw.median()),
            "median_step_to_capacity": float(ev_abs.step_to_capacity.median()),
            "q25_step_to_capacity": float(ev_abs.step_to_capacity.quantile(0.25)),
            "q75_step_to_capacity": float(ev_abs.step_to_capacity.quantile(0.75)),
            "season_counts": ev_abs.season.value_counts().to_dict(),
            "sites_with_events": int(ev_abs.site_code.nunique()),
        },
        "relative_rule": {
            "chp_sites": len(chp),
            "non_chp_sites": len(non),
            "chp_events": int(ev_rel.chp.sum()),
            "non_chp_events": int((~ev_rel.chp).sum()),
            "chp_rate": chp_rate,
            "non_chp_rate": non_rate,
            "rate_ratio": rr,
            "chp_step_day_share": float(share(r, "chp")),
            "non_chp_step_day_share": float(share(r, "non")),
            "chp_median_days": float(ev_rel[ev_rel.chp].days.median()),
            "non_chp_median_days": float(ev_rel[~ev_rel.chp].days.median()),
            **sens,
        },
        "forecast": fc,
    }
    update_summary("h2_steps", summary)
    print(pd.Series(summary["absolute_rule"]))
    print(pd.Series(summary["relative_rule"]))
    print(pd.Series(fc))
    return summary


if __name__ == "__main__":
    run()
