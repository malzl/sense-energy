"""H4  School holidays: lower daytime import on holiday weekdays.

Hypothesis (stated before the test): weekdays in school-holiday weeks have lower daytime import
than nearby term weekdays (staff leave, fewer elective lists).

Dates. England has no national machine-readable term calendar; local authorities and academies
set their own. Used here, as stated approximations:
  October half-term, the week most local authorities share: 23-27 Oct 2023, 28 Oct-1 Nov 2024
  (some authorities took 21-25 Oct), 27-31 Oct 2025.
  February half-term (secondary, same caveat): 13-17 Feb 2023, 12-16 Feb 2024, 17-21 Feb 2025,
  16-20 Feb 2026.
  Summer core: 28 Jul-29 Aug (all authorities on holiday), against term weekdays 1-16 Jul and
  8-30 Sep; the edges (17 Jul-27 Jul, 30 Aug-7 Sep) are left out.

Outcome: log of mean import 09:00-15:00 local (daylight all year, away from the clock-change
twilight), weekdays that are not bank holidays. Half-terms: holiday week against the three term
weeks either side, site x event and site x weekday effects, heating and cooling degrees.
Summer: core against the term windows, site x year and site x weekday effects, same weather.
Driscoll-Kraay errors. Sites without on-site generation, whole supply.

Second checks: night import 00:00-05:00 (placebo: no staff or lists at night); a placebo week
four weeks before each half-term (term on both sides); day minus night (log) as an alternative
measure; non-inpatient against inpatient sites. Forecast check: Chronos-3 Large errors on the
scored test days inside these holidays against nearby term weekdays.

Writes results/experiments/drivers/rhythm/h4_*.csv and h4_summary.json.
"""

import json

import common as c
import numpy as np
import pandas as pd

OCTOBER = ["2023-10-23", "2024-10-28", "2025-10-27"]
FEBRUARY = ["2023-02-13", "2024-02-12", "2025-02-17", "2026-02-16"]
SPAN = 21  # days either side of the holiday week
INPATIENT = ("acute inpatient", "community inpatient", "mental health")
PLACEBO_SHIFT = 28


def week_sample(d, mondays, shift=0):
    parts = []
    for e, mon in enumerate(pd.to_datetime(mondays)):
        start = mon - pd.Timedelta(days=shift)
        t = (d.date - start).dt.days
        g = d[(t >= -SPAN) & (t <= 4 + SPAN)].copy()
        g["event"] = e
        g["holiday"] = ((t >= 0) & (t <= 4)).loc[g.index].astype(int)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def summer_sample(d):
    md = d.date.dt.month * 100 + d.date.dt.day
    core = (md >= 728) & (md <= 829)
    term = ((md >= 701) & (md <= 716)) | ((md >= 908) & (md <= 930))
    g = d[core | term].copy()
    g["holiday"] = core.loc[g.index].astype(int)
    g["event"] = g.date.dt.year
    return g


def fit(g, y):
    f = c.dk_fit(g, f"{y} ~ holiday + hdd + cdd | site_code^event + site_code^dow")
    r = c.tidy(f, keep=["holiday"]).iloc[0]
    return dict(
        estimate=r.estimate,
        se=r.se,
        lo=r.lo,
        hi=r.hi,
        pct=100 * (np.exp(r.estimate) - 1),
        pct_lo=100 * (np.exp(r.lo) - 1),
        pct_hi=100 * (np.exp(r.hi) - 1),
        n=int(f._N),
        sites=int(g.site_code.nunique()),
        holiday_days=int(g[g.holiday.eq(1)].date.nunique()),
    )


def forecast_check():
    days = pd.read_parquet(c.SITE_FACTORS / "site_days.parquet")
    days = days[(days.day.dt.dayofweek < 5) & ~days.day.isin(c.bank_holidays())].copy()
    md = days.day.dt.month * 100 + days.day.dt.day
    oct_ht = days.day.between("2025-10-27", "2025-10-31")
    feb_ht = days.day.between("2026-02-16", "2026-02-20")
    summer = (md >= 728) & (md <= 829)
    near_term = (
        days.day.between("2025-09-29", "2025-11-21")
        | days.day.between("2026-01-26", "2026-03-13")
        | ((md >= 701) & (md <= 716))
        | ((md >= 908) & (md <= 930))
    ) & ~(oct_ht | feb_ht)
    days["cls"] = np.select(
        [oct_ht | feb_ht, summer, near_term],
        ["half-term weekday", "summer-core weekday", "nearby term weekday"],
        default="other",
    )
    days["abs_e"] = days.e_Large.abs()
    rows = []
    for cls, g in days[days.cls.ne("other")].groupby("cls"):
        s = g.groupby(["site", "trust"], as_index=False)[["e_Large", "abs_e"]].mean()
        lo_hi = c.trust_bootstrap(s, lambda x: [x.e_Large.mean(), x.abs_e.mean()])
        rows.append(
            dict(
                cls=cls,
                days=g.day.nunique(),
                dates=",".join(sorted(g.day.dt.strftime("%m-%d").unique())),
                site_days=len(g),
                bias=s.e_Large.mean(),
                bias_lo=lo_hi[0, 0],
                bias_hi=lo_hi[1, 0],
                abs_error=s.abs_e.mean(),
                abs_lo=lo_hi[0, 1],
                abs_hi=lo_hi[1, 1],
            )
        )
    return pd.DataFrame(rows)


def main():
    panel = c.daily_panel()
    d = panel[~panel.is_chp & panel.supply_ok & ~panel.weekend & ~panel.bank_holiday].copy()
    for col in ("core_kw", "night_kw"):
        d[f"log_{col}"] = np.log(d[col].where(d[col] > 0))
    d["day_minus_night"] = d.log_core_kw - d.log_night_kw
    d = d.dropna(subset=["log_core_kw", "log_night_kw", "hdd", "cdd"])
    rows = []

    def add(window, role, g, y):
        rows.append(dict(window=window, role=role, outcome=y, **fit(g, y)))
        r = rows[-1]
        print(window, role, y, round(r["pct"], 2), (round(r["pct_lo"], 2), round(r["pct_hi"], 2)))

    samples = {
        "October half-term": week_sample(d, OCTOBER),
        "February half-term": week_sample(d, FEBRUARY),
        "summer core": summer_sample(d),
    }
    for window, g in samples.items():
        add(window, "primary", g, "log_core_kw")
        add(window, "placebo: night", g, "log_night_kw")
        add(window, "alternative: day minus night", g, "day_minus_night")
        add(window, "non-inpatient sites", g[g["use"].eq("non-inpatient")], "log_core_kw")
        add(window, "inpatient sites", g[g["use"].isin(INPATIENT)], "log_core_kw")
        if window != "summer core":
            mondays = OCTOBER if window.startswith("October") else FEBRUARY
            add(
                window,
                "placebo: four weeks earlier",
                week_sample(d, mondays, shift=PLACEBO_SHIFT),
                "log_core_kw",
            )
        for e, ge in g.groupby("event"):
            add(window, f"event {e}", ge, "log_core_kw")
    res = pd.DataFrame(rows)
    res.to_csv(c.OUT / "h4_effects.csv", index=False)
    fc = forecast_check()
    fc.to_csv(c.OUT / "h4_forecast.csv", index=False)
    print(fc.round(2).to_string())
    summary = dict(
        october=OCTOBER,
        february=FEBRUARY,
        summer="28 Jul-29 Aug against 1-16 Jul and 8-30 Sep",
        effects=res.to_dict(orient="records"),
        forecast=fc.to_dict(orient="records"),
    )
    (c.OUT / "h4_summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
