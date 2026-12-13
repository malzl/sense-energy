"""Does daily hospital activity drive electricity import at NHS acute trusts? Six hypotheses,
stated here before the tests were run (2026-12-09). Prior: a null (HVAC, base load and idle
equipment dominate; an MRI exam uses about 20 kWh).

Outcome (H1-H3): a trust's daily import against its usual level, in % (panel.py): the sum
over the trust's sites WITHOUT on-site generation (CHP import swings by 20% or more from day
to day with the engines, which is plant, not demand), against the same weekday 1-3 weeks
either side. Trust-days moving more than 25% are dropped as plant or metering events (the
untrimmed fit is reported as a check). Every activity measure is taken against its usual
level the same way. Controls: deviations of the trust's heating dose (HDD14), cooling dose
(CDD20) and daily solar radiation from their usual; fixed effects for trust, weekday and
calendar month of the sample. Bank holidays and 24 Dec to 1 Jan are left out.

H1  Daily occupancy. Within a trust, a day with more G&A beds occupied than usual has import
    above usual. Slope: % import for each 1% more occupied beds (an elasticity). Expected 0.
    Data: winter UEC daily sitrep, four winters (Nov to Mar), acute trusts of the panel.
    Checks: (a) placebo: the occupancy deviation 28 days later; (b) acute inpatient sites
    without CHP only; (c) adult critical care occupancy instead of G&A; (d) date fixed effects
    (national shocks removed); (e) each winter alone; (f) all sites with CHP, untrimmed.
H2  Winter pressure. Escalation beds open (in % of core beds) and norovirus (D&V) bed closures
    (in % of G&A beds open) relate to import. Escalation: winters 2023-24 to 2025-26; D&V:
    all four. Checks: placebo 28 days later; monthly escalation beds of the year-round beds
    sitrep within trusts (trust and month effects, Dec 2022 to May 2026).
H3  Respiratory waves. COVID-19 occupied beds (UKHSA, trust, daily, year-round) and flu beds
    (winter sitrep, trust, daily), each in % of G&A beds above usual, relate to import; the
    weekly influenza hospital admission rate of the UKHSA region as a weekly check. Checks:
    placebo 28 days later; COVID-19 admissions instead of beds.
H4  Forecast screen. On scored test days (Chronos-3 Large, one day ahead), the absolute error
    |e_Large| and the site-scaled CRPS are larger when occupancy departs from usual. Trust-day
    means over the trust's scored sites; trust and month effects. Occupancy only exists on
    the winter 2025-26 test days; COVID-19 beds cover the whole test year (check). Also the
    signed error against the signed deviation, and the previous day's deviation (known at
    issue).
H5  Imaging volume. Within trusts, months with more MRI and CT tests (DM01, provider) have more
    import (trust and month-of-sample effects, monthly heating and cooling doses), Dec 2022
    to Mar 2026. Slope: elasticity. Checks: implied kWh for each extra exam against about
    20 kWh; negative control: audiology assessments (no large equipment).
H6  Cross-section. Across trusts, the test-year site-scaled CRPS against mean G&A occupancy of
    KH03 2025-26 (four quarters). Checks: the monthly beds sitrep occupancy over the test
    months; within trusts, monthly CRPS against the month's occupancy (trust and month
    effects).

95% intervals: whole-trust bootstrap (3,999 draws) for every slope; Driscoll-Kraay (trust
panel, 14-day kernel, weather_causal.site_vcov) for the daily fits as well.

Writes results/experiments/drivers/activity/{tests.csv, trust_days.parquet,
trust_months.csv, trusts.csv, test_days.csv, summary.json}.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel as P  # noqa: E402

DRAWS = int(__import__("os").environ.get("ACTIVITY_DRAWS", 3999))
SEED = 20261209
TRIM = 25.0
PLACEBO_SHIFT = 28
WEATHER = ["d_hdd", "d_cdd", "d_solar"]
OUT = P.OUT
ROWS = []
FE = FE_DEFAULT = ("ods_code", "dow", "ym")


# ------------------------------------------------------------------------------------------
# Estimation helpers
# ------------------------------------------------------------------------------------------


def _ols(y, x):
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta


def _codes(d, fe, trust_ids=None):
    """Integer codes of each fixed effect (the trust effect may be relabelled for draws)."""
    out = []
    for c in fe:
        if c == "ods_code" and trust_ids is not None:
            v = np.asarray(trust_ids)
        else:
            v = pd.factorize(d[c])[0]
        out.append((v, int(v.max()) + 1))
    return out


def _demean(m, groups, tol=1e-9, iters=500):
    """Alternating projections: residuals of every column on all fixed effects at once."""
    m = m.astype(float).copy()
    counts = [np.bincount(g, minlength=n) for g, n in groups]
    for _ in range(iters):
        change = 0.0
        for (g, n), c in zip(groups, counts, strict=True):
            for j in range(m.shape[1]):
                mean = np.bincount(g, weights=m[:, j], minlength=n) / np.maximum(c, 1)
                step = mean[g]
                change = max(change, float(np.abs(step).max()))
                m[:, j] -= step
        if change < tol:
            break
    return m


def fe_fit(d, y, xs, controls=(), fe=("ods_code",), trust_ids=None):
    """OLS of y on xs + controls, absorbing the fixed effects; returns the xs coefficients."""
    cols = [y, *xs, *controls]
    m = d[cols].to_numpy(float)
    m = _demean(m, _codes(d, fe, trust_ids)) if fe else m - m.mean(axis=0)
    x = m[:, 1:]
    keep = np.abs(x).max(axis=0) > 1e-9  # e.g. a cooling dose that is zero all winter
    beta = np.full(x.shape[1], np.nan)
    beta[keep] = _ols(m[:, 0], x[:, keep])
    return beta[: len(xs)]


def trust_boot(d, y, xs, controls=(), fe=("ods_code",), draws=DRAWS, seed=SEED):
    groups = d.groupby("ods_code").indices
    names = list(groups)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.choice(len(names), len(names))
        idx = np.concatenate([groups[names[i]] for i in pick])
        tid = np.concatenate([np.full(len(groups[names[i]]), k) for k, i in enumerate(pick)])
        b = d.iloc[idx]
        if all(np.ptp(b[x].to_numpy(float)) > 0 for x in xs):
            out.append(fe_fit(b, y, xs, controls, fe, trust_ids=tid))
    out = np.asarray(out)
    return np.nanquantile(out, 0.025, axis=0), np.nanquantile(out, 0.975, axis=0)


def dk_fit(d, y, xs, controls=(), fe=("ods_code",), date_col="date", period="D", lag=14):
    """Driscoll-Kraay over the trust panel; ``period`` D (lag in days), W or M (lag in weeks
    or months)."""
    import pyfixest as pf

    from sense_energy.analysis.weather_causal import site_vcov

    data = d.copy()
    when = pd.to_datetime(data[date_col])
    if period == "D":
        t = (when - when.min()).dt.days.to_numpy()
    elif period == "W":
        t = ((when - when.min()).dt.days // 7).to_numpy()
    else:
        t = (when.dt.year * 12 + when.dt.month).to_numpy()
        t = t - t.min()
    vcov, kw = site_vcov(data, date_col=date_col, site_col="ods_code", lag=lag, time_index=t)
    rhs = " + ".join(list(xs) + list(controls))
    fit = pf.feols(f"{y} ~ {rhs} | {' + '.join(fe)}", data=data, vcov=vcov, vcov_kwargs=kw)
    t = fit.tidy()
    return t.loc[list(xs), "Estimate"].to_numpy(), t.loc[list(xs), "Std. Error"].to_numpy()


def record(
    hyp,
    role,
    label,
    d,
    y,
    xs,
    controls=(),
    fe=("ods_code",),
    dk=True,
    scale=1.0,
    unit="",
    period="D",
    lag=14,
):
    """Fit, bootstrap and store one test (first regressor reported; others stored too)."""
    d = d.dropna(subset=[y, *xs, *controls]).reset_index(drop=True)
    est = fe_fit(d, y, xs, controls, fe)
    lo, hi = trust_boot(d, y, xs, controls, fe)
    se = np.full(len(xs), np.nan)
    if dk:
        try:
            _, se = dk_fit(d, y, xs, controls, fe, period=period, lag=lag)
        except Exception as exc:  # noqa: BLE001
            print("DK failed", label, exc)
    for k, x in enumerate(xs):
        ROWS.append(
            dict(
                hypothesis=hyp,
                role=role,
                label=label if k == 0 else f"{label} [{x}]",
                outcome=y,
                factor=x,
                controls="+".join(controls) or "none",
                fe="+".join(fe),
                n=len(d),
                trusts=d.ods_code.nunique(),
                slope=est[k] * scale,
                lo=lo[k] * scale,
                hi=hi[k] * scale,
                dk_lo=(est[k] - 1.96 * se[k]) * scale,
                dk_hi=(est[k] + 1.96 * se[k]) * scale,
                sd_x=d[x].std(),
                sd_y=d[y].std(),
                unit=unit,
            )
        )
    r = ROWS[-len(xs)]
    print(
        f"{hyp:3s} {role:9s} {label:58s} n={r['n']:5d} T={r['trusts']:2d} "
        f"{r['slope']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] DK [{r['dk_lo']:+.3f}, {r['dk_hi']:+.3f}]"
    )
    return d


NULLS = []


def shift_null(hyp, label, d, y, x, controls=(), fe=FE_DEFAULT, by=("ods_code",), step=7, edge=21):
    """Time-shift placebo distribution: within each unit (trust or trust-winter) the regressor
    is shifted circularly by 3 weeks to (length - 3 weeks), in steps of a week; the slope is
    refitted for each shift. Same autocorrelation, no alignment with the outcome."""
    d = d.dropna(subset=[y, x, *controls]).sort_values([*by, "date"]).reset_index(drop=True)
    actual = fe_fit(d, y, [x], controls, fe)[0]
    groups = d.groupby(list(by)).indices
    typical = int(np.median([len(v) for v in groups.values()]))
    shifts = [k for k in range(edge, typical - edge + 1, step)]
    vals = []
    for k in shifts:
        moved = d[x].to_numpy().copy()
        for idx in groups.values():
            moved[idx] = np.roll(d[x].to_numpy()[idx], k % len(idx))
        vals.append(fe_fit(d.assign(**{x: moved}), y, [x], controls, fe)[0])
    vals = np.asarray(vals)
    p = (1 + np.sum(np.abs(vals) >= abs(actual))) / (1 + len(vals))
    NULLS.append(
        dict(
            hypothesis=hyp,
            label=label,
            factor=x,
            actual=actual,
            null_lo=np.quantile(vals, 0.025),
            null_hi=np.quantile(vals, 0.975),
            null_sd=vals.std(),
            shifts=len(vals),
            p_value=p,
        )
    )
    print(
        f"{hyp} shift-null {label:45s} actual {actual:+.3f} null 95% [{np.quantile(vals, 0.025):+.3f}, {np.quantile(vals, 0.975):+.3f}] p={p:.3f} ({len(vals)} shifts)"
    )


# ------------------------------------------------------------------------------------------
# Daily trust panel with activity
# ------------------------------------------------------------------------------------------


def _with_calendar(d):
    d = d.copy()
    d["dow"] = d.date.dt.dayofweek
    d["ym"] = d.date.dt.strftime("%Y-%m")
    d["day"] = d.date.dt.strftime("%Y-%m-%d")
    d["winter"] = np.where(d.date.dt.month >= 7, d.date.dt.year, d.date.dt.year - 1)
    return d[~P.excluded_days(d.date)]


def _shifted(frame, col, days):
    """The value of ``col`` ``days`` later for the same trust (placebo)."""
    s = frame[["ods_code", "date", col]].copy()
    s["date"] = s.date - pd.Timedelta(days=days)
    name = f"{col}_p{days}" if days > 0 else f"{col}_lag{-days}"
    return frame.merge(s.rename(columns={col: name}), how="left")


def other_trust(d, col):
    """Placebo: each trust gets the deviation of the next acute trust (code order) that day."""
    codes = sorted(d.ods_code.unique())
    nxt = dict(zip(codes, codes[1:] + codes[:1], strict=True))
    s = d[["ods_code", "date", col]].copy()
    s["ods_code"] = s.ods_code.map({v: k for k, v in nxt.items()})
    return d.merge(s.rename(columns={col: f"{col}_other"}), how="left")


def daily_panel(site_filter, label):
    cache = OUT / f"cache/trust_days_{label}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    td = P.trust_days(site_filter)
    acute = sorted(
        set(pd.read_parquet(P.INTERIM / "uec_sitrep_daily.parquet").ods_code) & set(td.ods_code)
    )
    td = td[td.ods_code.isin(acute)]
    w = P.winter_activity(acute)
    c = P.covid_activity(acute)
    mb = P.monthly_beds(acute)[["ods_code", "month", "ga_avail"]]
    d = td.merge(w, on=["date", "ods_code"], how="left").merge(
        c, on=["date", "ods_code"], how="left"
    )
    d["month"] = d.date.dt.to_period("M").dt.to_timestamp()
    d = d.merge(mb, on=["ods_code", "month"], how="left")
    d["occ_dev"] = 100 * (d.occ / d.u_occ - 1)
    d["cc_dev"] = 100 * (d.cc_occ / d.u_cc_occ - 1)
    d["esc_dev"] = 100 * (d.esc - d.u_esc) / d.u_core
    d["dv_dev"] = 100 * (d.dv - d.u_dv) / d.u_open
    d["flu_dev"] = 100 * (d.flu - d.u_flu) / d.u_open
    d["covid_dev"] = 100 * (d.covid_beds - d.u_covid_beds) / d.ga_avail
    d["covid_adm_dev"] = 100 * (d.covid_admissions - d.u_covid_admissions) / d.ga_avail
    d["dv_any"] = (d.dv > 0).astype(float).where(d.dv.notna())
    d["dv_any_dev"] = d.dv_any - (d.u_dv > 0).astype(float).where(d.u_dv.notna())
    d = _with_calendar(d)
    for col in ("occ_dev", "esc_dev", "dv_dev", "flu_dev", "covid_dev", "cc_dev"):
        d = _shifted(d, col, PLACEBO_SHIFT)
        d = _shifted(d, col, -1)
        d = other_trust(d, col)
    d.to_parquet(cache, index=False)
    return d


def ukhsa_region() -> pd.Series:
    """UKHSA region (9) of each trust from its NHS commissioning region (7) and the mean site
    position: Midlands split at 1.55 W, North East and Yorkshire split at 54.4 N."""
    s = P.sites()
    g = s.groupby("ods_code").agg(
        region=("region", lambda x: x.mode().iloc[0]),
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
    )
    plain = {
        "EAST OF ENGLAND": "East of England",
        "LONDON": "London",
        "NORTH WEST": "North West",
        "SOUTH EAST": "South East",
        "SOUTH WEST": "South West",
    }

    def one(r):
        name = r.region.replace(" COMMISSIONING REGION", "")
        if name == "MIDLANDS":
            return "West Midlands" if r.lon < -1.55 else "East Midlands"
        if name == "NORTH EAST AND YORKSHIRE":
            return "North East" if r.lat > 54.4 else "Yorkshire and Humber"
        return plain[name]

    return g.apply(one, axis=1)


def weekly_flu(d):
    """Trust-weeks: import against usual (mean of daily deviations) and the region's weekly
    influenza admission rate against the mean of weeks 1-3 either side."""
    tw = d.assign(week=d.date - pd.to_timedelta(d.date.dt.dayofweek, unit="D"))
    tw = tw.groupby(["ods_code", "week"], as_index=False).agg(
        dev_y=("dev_y", "mean"),
        d_hdd=("d_hdd", "mean"),
        d_cdd=("d_cdd", "mean"),
        d_solar=("d_solar", "mean"),
        days=("dev_y", "size"),
    )
    tw = tw[tw.days >= 5]
    tw["ukhsa_region"] = tw.ods_code.map(ukhsa_region())
    f = pd.read_parquet(P.INTERIM / "ukhsa_flu_region_weekly.parquet")
    p = f.pivot(index="date", columns="ukhsa_region", values="flu_admission_rate")
    p = p.reindex(pd.date_range(p.index.min(), p.index.max(), freq="7D"))
    stack = np.stack([p.shift(-k).to_numpy(float) for k in (-3, -2, -1, 1, 2, 3)])
    u = pd.DataFrame(np.nanmean(stack, axis=0), index=p.index, columns=p.columns)
    dev = (p - u).stack().rename("flu_rate_dev").rename_axis(["week", "ukhsa_region"]).reset_index()
    tw = tw.merge(dev, on=["week", "ukhsa_region"], how="left")
    tw["date"] = tw.week
    tw["ym"] = tw.week.dt.strftime("%Y-%m")
    return tw


# ------------------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------------------


def h1_to_h3(d, d_acute, d_all):
    t = d[d.dev_y.abs() <= TRIM]
    ta = d_acute[d_acute.dev_y.abs() <= TRIM]
    w = WEATHER
    unit = "% import for each 1% more"
    record(
        "H1",
        "primary",
        "G&A occupancy, sites without CHP",
        t,
        "dev_y",
        ["occ_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H1", "placebo", "occupancy 28 days later", t, "dev_y", ["occ_dev_p28"], w, FE, unit=unit
    )
    record(
        "H1",
        "check",
        "acute inpatient sites without CHP",
        ta,
        "dev_y",
        ["occ_dev"],
        w,
        FE,
        unit=unit,
    )
    record("H1", "check", "adult critical care occupancy", t, "dev_y", ["cc_dev"], w, FE, unit=unit)
    record(
        "H1",
        "check",
        "date fixed effects",
        t,
        "dev_y",
        ["occ_dev"],
        w,
        ("ods_code", "day"),
        unit=unit,
    )
    record("H1", "check", "untrimmed", d, "dev_y", ["occ_dev"], w, FE, unit=unit)
    tall = d_all[d_all.dev_y.abs() <= TRIM]
    record(
        "H1", "check", "all sites incl. CHP, trimmed", tall, "dev_y", ["occ_dev"], w, FE, unit=unit
    )
    record(
        "H1", "check", "previous day's occupancy", t, "dev_y", ["occ_dev_lag1"], w, FE, unit=unit
    )
    # Added after the explainer figure showed occupancy and import both dipping before
    # Christmas (a calendar co-movement): leave out 15 Dec to 7 Jan entirely.
    md = t.date.dt.month * 100 + t.date.dt.day
    t_season = t[~((md >= 1215) | (md <= 107))]
    record(
        "H1", "check", "without 15 Dec to 7 Jan", t_season, "dev_y", ["occ_dev"], w, FE, unit=unit
    )
    record(
        "H1",
        "placebo",
        "another trust's occupancy, same day",
        t,
        "dev_y",
        ["occ_dev_other"],
        w,
        FE,
        unit=unit,
    )
    for winter, g in t.groupby("winter"):
        if g.occ_dev.notna().sum() > 200:
            record(
                "H1",
                "split",
                f"winter {winter}-{winter + 1 - 2000}",
                g,
                "dev_y",
                ["occ_dev"],
                w,
                FE,
                unit=unit,
            )
            gs = t_season[t_season.winter.eq(winter)]
            record(
                "H1",
                "split",
                f"winter {winter}-{winter + 1 - 2000} without 15 Dec to 7 Jan",
                gs,
                "dev_y",
                ["occ_dev"],
                w,
                FE,
                unit=unit,
            )

    unit = "% import for each 1 point of beds"
    record(
        "H2",
        "primary",
        "escalation beds open (% of core)",
        t,
        "dev_y",
        ["esc_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H2", "primary", "D&V closures (% of G&A beds)", t, "dev_y", ["dv_dev"], w, FE, unit=unit
    )
    record(
        "H2",
        "check",
        "escalation and D&V together",
        t,
        "dev_y",
        ["esc_dev", "dv_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H2", "placebo", "escalation 28 days later", t, "dev_y", ["esc_dev_p28"], w, FE, unit=unit
    )
    record("H2", "placebo", "D&V 28 days later", t, "dev_y", ["dv_dev_p28"], w, FE, unit=unit)
    record(
        "H2",
        "check",
        "any D&V closure (day vs usual share)",
        t,
        "dev_y",
        ["dv_any_dev"],
        w,
        FE,
        unit="% import, closure day",
    )
    record(
        "H2",
        "check",
        "escalation, acute sites without CHP",
        ta,
        "dev_y",
        ["esc_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H2",
        "check",
        "escalation, date fixed effects",
        t,
        "dev_y",
        ["esc_dev"],
        w,
        ("ods_code", "day"),
        unit=unit,
    )
    record(
        "H2",
        "check",
        "D&V, date fixed effects",
        t,
        "dev_y",
        ["dv_dev"],
        w,
        ("ods_code", "day"),
        unit=unit,
    )

    record(
        "H3",
        "primary",
        "COVID-19 beds (% of G&A beds), year-round",
        t,
        "dev_y",
        ["covid_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H3",
        "primary",
        "flu beds (% of G&A beds), winters",
        t,
        "dev_y",
        ["flu_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H3",
        "placebo",
        "COVID-19 beds 28 days later",
        t,
        "dev_y",
        ["covid_dev_p28"],
        w,
        FE,
        unit=unit,
    )
    record("H3", "placebo", "flu beds 28 days later", t, "dev_y", ["flu_dev_p28"], w, FE, unit=unit)
    record(
        "H3",
        "check",
        "COVID-19 admissions (% of G&A beds)",
        t,
        "dev_y",
        ["covid_adm_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H3",
        "check",
        "COVID-19 beds, acute sites without CHP",
        ta,
        "dev_y",
        ["covid_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H3",
        "check",
        "COVID-19 beds without 15 Dec to 7 Jan",
        t_season,
        "dev_y",
        ["covid_dev"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H3",
        "check",
        "COVID-19 beds, date fixed effects",
        t,
        "dev_y",
        ["covid_dev"],
        w,
        ("ods_code", "day"),
        unit=unit,
    )
    record(
        "H3",
        "placebo",
        "another trust's COVID-19 beds, same day",
        t,
        "dev_y",
        ["covid_dev_other"],
        w,
        FE,
        unit=unit,
    )
    record(
        "H3",
        "check",
        "flu beds, date fixed effects",
        t,
        "dev_y",
        ["flu_dev"],
        w,
        ("ods_code", "day"),
        unit=unit,
    )
    for year, g in t.groupby(t.date.dt.year):
        if g.covid_dev.notna().sum() > 500:
            record(
                "H3", "split", f"COVID-19 beds, {year}", g, "dev_y", ["covid_dev"], w, FE, unit=unit
            )
    tw = t.assign(tw=t.ods_code + t.winter.astype(str))
    shift_null("H1", "G&A occupancy", tw, "dev_y", "occ_dev", w, FE, by=("tw",), step=2, edge=10)
    shift_null("H2", "escalation beds", tw, "dev_y", "esc_dev", w, FE, by=("tw",), step=2, edge=10)
    shift_null("H2", "D&V closures", tw, "dev_y", "dv_dev", w, FE, by=("tw",), step=2, edge=10)
    shift_null("H3", "flu beds", tw, "dev_y", "flu_dev", w, FE, by=("tw",), step=2, edge=10)
    shift_null(
        "H3", "COVID-19 beds", t, "dev_y", "covid_dev", w, FE, by=("ods_code",), step=14, edge=56
    )
    wk = weekly_flu(t)
    record(
        "H3",
        "check",
        "regional flu admission rate (weekly, per 100,000)",
        wk,
        "dev_y",
        ["flu_rate_dev"],
        w,
        ("ods_code", "ym"),
        unit="% import for each 1 per 100,000",
        period="W",
        lag=4,
    )
    return wk


def test_days():
    """Scored test days of Chronos-3 Large with the trust's activity deviations."""
    s = P.sites()
    days = pd.read_parquet(P.SITE_FACTORS / "site_days.parquet")
    days = days.merge(
        s[["site_code", "ods_code", "use", "no_chp"]], left_on="site", right_on="site_code"
    )
    days["abs_e"] = days.e_Large.abs()
    days["ncrps"] = 100 * days.crps / days.y
    td = days.groupby(["ods_code", "day"], as_index=False).agg(
        abs_e=("abs_e", "mean"),
        e=("e_Large", "mean"),
        ncrps=("ncrps", "mean"),
        sites=("site", "nunique"),
        temp=("temp", "mean"),
    )
    codes = td.ods_code.unique()
    w = P.winter_activity(codes)
    w["occ_dev"] = 100 * (w.occ / w.u_occ - 1)
    c = P.covid_activity(codes)
    c["month"] = c.date.dt.to_period("M").dt.to_timestamp()
    c = c.merge(P.monthly_beds(codes)[["ods_code", "month", "ga_avail"]], how="left")
    c["covid_dev"] = 100 * (c.covid_beds - c.u_covid_beds) / c.ga_avail
    act = w[["ods_code", "date", "occ_dev"]].merge(
        c[["ods_code", "date", "covid_dev"]], on=["ods_code", "date"], how="outer"
    )
    act = act[~P.excluded_days(act.date)]
    act = _shifted(act, "occ_dev", -1)
    td = td.merge(act.rename(columns={"date": "day"}), on=["ods_code", "day"], how="left")
    td["abs_occ"] = td.occ_dev.abs()
    td["abs_occ_prev"] = td["occ_dev_lag1"].abs()
    td["abs_covid"] = td.covid_dev.abs()
    td["ym"] = td.day.dt.strftime("%Y-%m")
    td["date"] = td.day
    return td


def h4(td):
    fe = ("ods_code", "ym")
    occ = td.dropna(subset=["occ_dev"])
    record(
        "H4",
        "primary",
        "|error| vs |occupancy deviation|",
        occ,
        "abs_e",
        ["abs_occ"],
        (),
        fe,
        dk=False,
        unit="points for each 1%",
    )
    record(
        "H4",
        "check",
        "CRPS vs |occupancy deviation|",
        occ,
        "ncrps",
        ["abs_occ"],
        (),
        fe,
        dk=False,
        unit="points for each 1%",
    )
    record(
        "H4",
        "check",
        "signed error vs occupancy deviation",
        occ,
        "e",
        ["occ_dev"],
        (),
        fe,
        dk=False,
        unit="points for each 1%",
    )
    record(
        "H4",
        "check",
        "|error| vs previous day's |deviation|",
        occ,
        "abs_e",
        ["abs_occ_prev"],
        (),
        fe,
        dk=False,
        unit="points for each 1%",
    )
    record(
        "H4",
        "check",
        "|error| vs |COVID-19 beds deviation|, test year",
        td,
        "abs_e",
        ["abs_covid"],
        (),
        fe,
        dk=False,
        unit="points for each 1 point",
    )
    record(
        "H4",
        "check",
        "CRPS vs |COVID-19 beds deviation|, test year",
        td,
        "ncrps",
        ["abs_covid"],
        (),
        fe,
        dk=False,
        unit="points for each 1 point",
    )
    record(
        "H4",
        "check",
        "signed error vs COVID-19 beds deviation, test year",
        td,
        "e",
        ["covid_dev"],
        (),
        fe,
        dk=False,
        unit="points for each 1 point",
    )
    shift_null(
        "H4",
        "|error| vs |occupancy deviation|",
        occ,
        "abs_e",
        "abs_occ",
        (),
        fe,
        by=("ods_code",),
        step=1,
        edge=2,
    )
    shift_null(
        "H4",
        "|error| vs |COVID-19 beds deviation|",
        td,
        "abs_e",
        "abs_covid",
        (),
        fe,
        by=("ods_code",),
        step=3,
        edge=6,
    )


def dm01_months():
    dm = pd.read_parquet(P.INTERIM / "dm01_monthly.parquet")
    keep = {"MRI": "mri", "CT": "ct", "AUDIOLOGY_ASSESSMENTS": "audiology"}
    dm = dm[dm.test.isin(keep)].assign(test=lambda x: x.test.map(keep))
    wide = dm.pivot_table(
        index=["ods_code", "month"], columns="test", values="activity"
    ).reset_index()
    tot = (
        pd.read_parquet(P.INTERIM / "dm01_monthly.parquet")
        .groupby(["ods_code", "month"], as_index=False)
        .activity.sum()
        .rename(columns={"activity": "all_tests"})
    )
    return wide.merge(tot, on=["ods_code", "month"], how="left")


def _dm01_frame(site_filter):
    tm = P.trust_months(site_filter)
    dm = dm01_months()
    m = tm.merge(dm, on=["ods_code", "month"], how="inner")
    days = m.month.dt.days_in_month
    for c in ("mri", "ct", "audiology", "all_tests"):
        m[f"{c}_day"] = m[c] / days
        m[f"log_{c}"] = np.log(m[f"{c}_day"].where(m[c] > 0))
    m["log_kwh"] = np.log(m.kwh)
    m["ym"] = m.month.dt.strftime("%Y-%m")
    m["date"] = m.month
    return m[m.ods_code.isin(m.dropna(subset=["log_mri"]).ods_code.unique())]


def h5():
    m = _dm01_frame(lambda s: s.no_chp)
    m_all = _dm01_frame(None)
    fe = ("ods_code", "ym")
    ctl = ("hdd", "cdd")
    unit = "% import for each 1% more tests"
    mk = dict(period="M", lag=3)
    record(
        "H5",
        "primary",
        "MRI tests (elasticity)",
        m,
        "log_kwh",
        ["log_mri"],
        ctl,
        fe,
        unit=unit,
        **mk,
    )
    record(
        "H5", "primary", "CT tests (elasticity)", m, "log_kwh", ["log_ct"], ctl, fe, unit=unit, **mk
    )
    record(
        "H5",
        "check",
        "MRI and CT together",
        m,
        "log_kwh",
        ["log_mri", "log_ct"],
        ctl,
        fe,
        unit=unit,
        **mk,
    )
    record(
        "H5", "check", "all DM01 tests", m, "log_kwh", ["log_all_tests"], ctl, fe, unit=unit, **mk
    )
    record(
        "H5",
        "placebo",
        "audiology assessments (negative control)",
        m,
        "log_kwh",
        ["log_audiology"],
        ctl,
        fe,
        unit=unit,
        **mk,
    )
    record(
        "H5",
        "check",
        "kWh for each extra MRI exam",
        m,
        "kwh",
        ["mri_day"],
        ctl,
        fe,
        unit="kWh for each exam",
        **mk,
    )
    record(
        "H5",
        "check",
        "kWh for each extra CT exam",
        m,
        "kwh",
        ["ct_day"],
        ctl,
        fe,
        unit="kWh for each exam",
        **mk,
    )
    record(
        "H5",
        "check",
        "MRI tests, all sites incl. CHP",
        m_all,
        "log_kwh",
        ["log_mri"],
        ctl,
        fe,
        unit=unit,
        **mk,
    )
    record(
        "H5",
        "check",
        "CT tests, all sites incl. CHP",
        m_all,
        "log_kwh",
        ["log_ct"],
        ctl,
        fe,
        unit=unit,
        **mk,
    )
    return m


def _slope_sd(frame, outcome, factor, seed=SEED):
    """Cross-trust slope for each SD of the factor; whole-trust bootstrap (one row each)."""
    from scipy.stats import spearmanr

    d = frame.dropna(subset=[outcome, factor]).reset_index(drop=True)
    z = (d[factor] - d[factor].mean()) / d[factor].std()
    x = np.column_stack([np.ones(len(d)), z])
    est = _ols(d[outcome].to_numpy(), x)[1]
    rng = np.random.default_rng(seed)
    boots, rhos = [], []
    for _ in range(DRAWS):
        idx = rng.choice(len(d), len(d))
        if np.ptp(z.to_numpy()[idx]) == 0:
            continue
        boots.append(_ols(d[outcome].to_numpy()[idx], x[idx])[1])
        rhos.append(spearmanr(d[factor].to_numpy()[idx], d[outcome].to_numpy()[idx]).statistic)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return (
        d,
        est,
        lo,
        hi,
        spearmanr(d[factor], d[outcome]).statistic,
        np.nanquantile(rhos, [0.025, 0.975]),
    )


def h6():
    tm = pd.read_csv(P.SITE_FACTORS / "trust_months.csv", parse_dates=["month"])
    trusts = tm.groupby("ods_code", as_index=False).agg(
        ncrps=("ncrps", "mean"), months=("month", "size")
    )
    kh = pd.read_parquet(P.INTERIM / "kh03_quarterly_2024_26.parquet")
    kh = kh[kh.sector.eq("General & Acute") & kh.quarter_end.between("2025-06-30", "2026-03-31")]
    kh = kh.groupby("ods_code").agg(
        occupied=("occupied", "sum"), available=("available", "sum"), q=("quarter_end", "nunique")
    )
    kh = kh[(kh.available > 0) & (kh.q == 4)]
    trusts["kh03_2526"] = trusts.ods_code.map(100 * kh.occupied / kh.available)
    trusts["beds_2526"] = trusts.ods_code.map(kh.available / 4)
    mb = P.monthly_beds(trusts.ods_code)
    mb = mb[mb.month.between("2025-06-01", "2026-05-01")]
    occ = mb.groupby("ods_code").apply(
        lambda g: 100 * g.ga_occ.sum() / g.ga_avail.sum(), include_groups=False
    )
    trusts["sitrep_2526"] = trusts.ods_code.map(occ)
    old = tm.groupby("ods_code").occupancy.first()
    trusts["kh03_2324"] = trusts.ods_code.map(old)
    for role, factor in (
        ("primary", "kh03_2526"),
        ("check", "sitrep_2526"),
        ("check", "kh03_2324"),
    ):
        d, est, lo, hi, rho, rci = _slope_sd(trusts, "ncrps", factor)
        k = 5 / d[factor].std()  # points of CRPS for each 5 points fuller
        ROWS.append(
            dict(
                hypothesis="H6",
                role=role,
                label=f"CRPS across trusts vs {factor} occupancy",
                outcome="ncrps",
                factor=factor,
                controls="none",
                fe="none",
                n=len(d),
                trusts=len(d),
                slope=est * k,
                lo=lo * k,
                hi=hi * k,
                dk_lo=np.nan,
                dk_hi=np.nan,
                sd_x=d[factor].std(),
                sd_y=d.ncrps.std(),
                unit="CRPS points for each 5 points fuller",
                rho=rho,
                rho_lo=rci[0],
                rho_hi=rci[1],
            )
        )
        print(
            f"H6  {role:9s} {factor:12s} n={len(d)} {est * k:+.2f} [{lo * k:+.2f}, {hi * k:+.2f}] rho {rho:+.2f}"
        )
    # within trusts: monthly CRPS against the month's occupancy (trust and month effects)
    mb = P.monthly_beds(tm.ods_code.unique())
    mb["occ_m"] = 100 * mb.ga_occ / mb.ga_avail
    w = tm.merge(mb[["ods_code", "month", "occ_m"]], on=["ods_code", "month"], how="inner")
    w["ym"] = w.month.dt.strftime("%Y-%m")
    w["date"] = w.month
    record(
        "H6",
        "check",
        "monthly CRPS within trusts vs month's occupancy",
        w,
        "ncrps",
        ["occ_m"],
        (),
        ("ods_code", "ym"),
        unit="CRPS points for each 1 point",
        period="M",
        lag=3,
    )
    return trusts, w


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cache").mkdir(exist_ok=True)
    d = daily_panel(lambda s: s.no_chp, "nochp")
    d_acute = daily_panel(lambda s: s.no_chp & s.use.eq("acute inpatient"), "acute_nochp")
    d_all = daily_panel(None, "all")
    wk = h1_to_h3(d, d_acute, d_all)
    td = test_days()
    h4(td)
    m = h5()
    trusts, w = h6()
    tests = pd.DataFrame(ROWS)
    tests.to_csv(OUT / "tests.csv", index=False)
    nulls = pd.DataFrame(NULLS)
    nulls.to_csv(OUT / "shift_nulls.csv", index=False)
    keep = [
        "date",
        "ods_code",
        "dev_y",
        "y",
        "usual",
        "n_sites",
        *WEATHER,
        "occ_dev",
        "cc_dev",
        "esc_dev",
        "dv_dev",
        "flu_dev",
        "covid_dev",
        "covid_adm_dev",
        "occ",
        "u_occ",
        "winter",
    ]
    d[keep].to_parquet(OUT / "trust_days.parquet", index=False)
    wk.to_csv(OUT / "trust_weeks_flu.csv", index=False)
    td.drop(columns=["date"]).to_csv(OUT / "test_days.csv", index=False)
    m.to_csv(OUT / "trust_months_dm01.csv", index=False)
    trusts.to_csv(OUT / "trusts.csv", index=False)
    w.to_csv(OUT / "trust_months_crps.csv", index=False)
    summary = describe(d, d_acute, td, m, trusts, tests)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("wrote", OUT / "summary.json")


def describe(d, d_acute, td, m, trusts, tests):
    t = d[d.dev_y.abs() <= TRIM]
    occ = t.dropna(subset=["occ_dev"])
    return dict(
        stated="2026-12-09, before the tests; see analysis.py docstring",
        draws=DRAWS,
        trim_pct=TRIM,
        daily=dict(
            trusts=int(d.ods_code.nunique()),
            trust_days=int(len(d)),
            trust_days_trimmed=int(len(t)),
            dropped_share=float(1 - len(t) / len(d)),
            winter_trust_days_with_occupancy=int(len(occ)),
            occ_dev_sd=float(occ.occ_dev.std()),
            occ_dev_p90_abs=float(occ.occ_dev.abs().quantile(0.9)),
            dev_y_sd=float(occ.dev_y.std()),
            winters=sorted(int(x) for x in occ.winter.unique()),
            esc_trust_days=int(t.esc_dev.notna().sum()),
            dv_trust_days=int(t.dv_dev.notna().sum()),
            dv_closure_days=int((t.dv_dev.notna() & (d.loc[t.index, "dv_any"] > 0)).sum())
            if "dv_any" in d
            else None,
            covid_trust_days=int(t.covid_dev.notna().sum()),
            acute_only_trusts=int(d_acute.ods_code.nunique()),
        ),
        test_days=dict(
            trust_days=int(len(td)),
            with_occupancy=int(td.occ_dev.notna().sum()),
            trusts_with_occupancy=int(td.dropna(subset=["occ_dev"]).ods_code.nunique()),
        ),
        dm01=dict(
            trust_months=int(len(m.dropna(subset=["log_mri"]))),
            trusts=int(m.ods_code.nunique()),
            mri_per_day_median=float(m.mri_day.median()),
            kwh_per_day_median=float(m.kwh.median()),
        ),
        cross_section=dict(trusts_kh03=int(trusts.kh03_2526.notna().sum())),
        tests=tests.to_dict(orient="records"),
        shift_nulls=pd.DataFrame(NULLS).to_dict(orient="records"),
    )


if __name__ == "__main__":
    main()
