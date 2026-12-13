"""H3  Christmas: weekdays from 24 December to 1 January behave like bank holidays.

Hypothesis (stated before the test): on weekdays from 24 Dec to 1 Jan that are not bank
holidays, the daytime cut in import is near the weekend level.

Data: daily site panel (``common.daily_panel``), daytime = 08:00-18:00 local, night =
00:00-05:00 local. Winters 2022/23 (record starts 7 Dec 2022) to 2025/26; window 20 Nov - 25 Jan.
Day classes: ordinary weekday (reference), ordinary weekend, Christmas bank holiday (25, 26 Dec,
1 Jan and substitute days), Christmas weekday (24 Dec-1 Jan, Mon-Fri, not a bank holiday),
Christmas weekend, return weekday (first two weekdays after 1 Jan that are not bank holidays).

Primary test: log daytime import on the classes with site x winter effects and heating degrees
(daily mean, base 14 C); Driscoll-Kraay errors. The Christmas-weekday cut minus the weekend cut
(log points) and their ratio (delta method). Sites without on-site generation, whole supply.
Second checks: night import (placebo: the weekend and holiday cut is a daytime cut), each winter
apart, inpatient against non-inpatient sites, and the share of the weekday daytime excess over
night that disappears. Bank holidays outside Christmas (whole record, site x month effects)
for reference.

Forecast check: the Chronos-3 Large median error (reading minus forecast, % of the day's import)
on the scored test days near Christmas 2025 (the scored days are every fifth day; bank holidays
were not archived) against the same day type in November-February.

Writes results/experiments/drivers/rhythm/h3_*.csv and h3_summary.json.
"""

import json

import common as c
import numpy as np
import pandas as pd

CLASSES = ["weekend", "xmas_bh", "xmas_weekday", "xmas_weekend", "jan_return"]
NAMES = {
    "weekend": "ordinary weekend",
    "xmas_bh": "Christmas bank holiday",
    "xmas_weekday": "Christmas weekday",
    "xmas_weekend": "Christmas weekend",
    "jan_return": "first weekdays of January",
}


def classify(frame):
    d = frame.date
    md = d.dt.month * 100 + d.dt.day
    winter = np.where(d.dt.month >= 11, d.dt.year, d.dt.year - 1)
    in_window = (md >= 1120) | (md <= 125)
    xmas = (md >= 1224) | (md <= 101)
    bh = frame.bank_holiday
    weekend = frame.weekend
    out = frame.assign(winter=winter, in_window=in_window)
    out["xmas_bh"] = (in_window & bh).astype(int)
    out["xmas_weekday"] = (xmas & ~bh & ~weekend).astype(int)
    out["xmas_weekend"] = (xmas & ~bh & weekend).astype(int)
    out["weekend"] = (~xmas & weekend & ~bh).astype(int)
    # First two non-holiday weekdays after 1 January
    jan = (d.dt.month == 1) & (d.dt.day >= 2) & ~weekend & ~bh
    first = (
        out[jan][["date", "winter"]]
        .drop_duplicates()
        .sort_values("date")
        .groupby("winter")
        .head(2)
        .date
    )
    out["jan_return"] = d.isin(first).astype(int)
    return out


def fit_classes(d, y, fe="site_code^winter"):
    fit = c.dk_fit(d, f"{y} ~ {' + '.join(CLASSES)} + hdd | {fe}")
    t = c.tidy(fit, keep=CLASSES)
    t["pct"] = 100 * (np.exp(t.estimate) - 1)
    t["pct_lo"] = 100 * (np.exp(t.lo) - 1)
    t["pct_hi"] = 100 * (np.exp(t.hi) - 1)
    diff = c.contrast(fit, {"xmas_weekday": 1, "weekend": -1})
    names = list(fit.coef().index)
    i, j = names.index("xmas_weekday"), names.index("weekend")
    b = fit.coef().to_numpy()
    r = b[i] / b[j]
    g = np.zeros(len(b))
    g[i], g[j] = 1 / b[j], -b[i] / b[j] ** 2
    se = float(np.sqrt(g @ fit._vcov @ g))
    ratio = dict(estimate=r, se=se, lo=r - 1.96 * se, hi=r + 1.96 * se)
    return t, diff, ratio, int(fit._N), int(d.site_code.nunique())


def forecast_check():
    days = pd.read_parquet(c.SITE_FACTORS / "site_days.parquet")
    days["dow"] = days.day.dt.dayofweek
    winter = days.day.dt.month.isin([11, 12, 1, 2])
    md = days.day.dt.month * 100 + days.day.dt.day
    xmas = (md >= 1224) | (md <= 101)
    hol = c.bank_holidays()
    days["cls"] = np.select(
        [
            xmas,
            days.day.eq(pd.Timestamp("2026-01-02")),
            days.day.eq(pd.Timestamp("2025-12-23")),
            winter & days.day.isin(hol),
            winter & (days.dow >= 5),
            winter & (days.dow < 5),
        ],
        [
            "Christmas window",
            "2 January",
            "23 December",
            "winter bank holiday",
            "winter weekend",
            "winter weekday",
        ],
        default="other",
    )
    days["abs_e"] = days.e_Large.abs()
    days["ncrps"] = 100 * days.crps / days.y
    rows = []
    for cls, g in days.groupby("cls"):
        if cls == "other":
            continue
        s = g.groupby(["site", "trust"], as_index=False)[["e_Large", "abs_e", "ncrps"]].mean()
        lo_hi = c.trust_bootstrap(s, lambda x: [x.e_Large.mean(), x.abs_e.mean(), x.ncrps.mean()])
        rows.append(
            dict(
                cls=cls,
                days=g.day.nunique(),
                dates=",".join(sorted(g.day.dt.strftime("%Y-%m-%d").unique()))
                if g.day.nunique() <= 3
                else "",
                site_days=len(g),
                bias=s.e_Large.mean(),
                bias_lo=lo_hi[0, 0],
                bias_hi=lo_hi[1, 0],
                abs_error=s.abs_e.mean(),
                abs_lo=lo_hi[0, 1],
                abs_hi=lo_hi[1, 1],
                ncrps=s.ncrps.mean(),
                ncrps_lo=lo_hi[0, 2],
                ncrps_hi=lo_hi[1, 2],
            )
        )
    return pd.DataFrame(rows)


def main():
    panel = c.daily_panel()
    d = panel[~panel.is_chp & panel.supply_ok].copy()
    d = classify(d)
    for col in ("day_kw", "night_kw"):
        d[f"log_{col}"] = np.log(d[col].where(d[col] > 0))
    w = d[d.in_window].dropna(subset=["log_day_kw", "log_night_kw", "hdd"])
    print("window rows", len(w), "sites", w.site_code.nunique(), flush=True)

    rows, contrasts = [], []

    def run(label, frame, y):
        t, diff, ratio, n, ns = fit_classes(frame, y)
        t["sample"], t["outcome"], t["n"], t["sites"] = label, y, n, ns
        rows.append(t)
        contrasts.append(
            dict(
                sample=label, outcome=y, n=n, sites=ns, **{f"diff_{k}": v for k, v in diff.items()}
            )
            | {f"ratio_{k}": v for k, v in ratio.items()}
        )

    run("all winters", w, "log_day_kw")
    run("all winters", w, "log_night_kw")
    for yr, g in w.groupby("winter"):
        run(f"winter {yr}/{str(yr + 1)[-2:]}", g, "log_day_kw")
    inpatient = w["use"].isin(["acute inpatient", "community inpatient", "mental health"])
    run("inpatient sites", w[inpatient], "log_day_kw")
    run("non-inpatient sites", w[w["use"].eq("non-inpatient")], "log_day_kw")
    run("acute inpatient sites", w[w["use"].eq("acute inpatient")], "log_day_kw")
    effects = pd.concat(rows, ignore_index=True)
    effects["class"] = effects.term.map(NAMES)
    effects.to_csv(c.OUT / "h3_effects.csv", index=False)
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(c.OUT / "h3_contrasts.csv", index=False)
    print(effects[effects["sample"].eq("all winters")].round(3).to_string(), flush=True)
    print(contrasts.round(3).to_string(), flush=True)

    # Share of the weekday daytime excess (day minus night) that disappears
    w = w.assign(excess=w.day_kw - w.night_kw)
    ref = w[(w[CLASSES].sum(axis=1) == 0) & ~w.weekend].groupby(["site_code", "winter"]).excess
    w["ref_excess"] = w.set_index(["site_code", "winter"]).index.map(ref.median())
    share = []
    for cls in CLASSES:
        g = w[w[cls].eq(1)]
        s = g.assign(lost=100 * (1 - g.excess / g.ref_excess)).query("ref_excess > 0")
        s = s.groupby(["site_code", "trust"], as_index=False).lost.median()
        lo, hi = c.trust_bootstrap(s, lambda x: x.lost.median())
        share.append(dict(cls=NAMES[cls], sites=len(s), lost_median=s.lost.median(), lo=lo, hi=hi))
    share = pd.DataFrame(share)
    share.to_csv(c.OUT / "h3_excess_share.csv", index=False)
    print(share.round(1).to_string(), flush=True)

    # Bank holidays outside Christmas, whole record
    full = d.dropna(subset=["log_day_kw", "log_night_kw", "hdd", "cdd"]).copy()
    md = full.date.dt.month * 100 + full.date.dt.day
    xmas = (md >= 1224) | (md <= 101)
    full = full[~xmas]
    full["bh_other"] = full.bank_holiday.astype(int)
    full["wkend"] = (full.weekend & ~full.bank_holiday).astype(int)
    full["ym"] = full.date.dt.strftime("%Y-%m")
    other = []
    for y in ("log_day_kw", "log_night_kw"):
        fit = c.dk_fit(full, f"{y} ~ bh_other + wkend + hdd + cdd | site_code^ym")
        t = c.tidy(fit, keep=["bh_other", "wkend"])
        t["outcome"] = y
        t["pct"] = 100 * (np.exp(t.estimate) - 1)
        t["pct_lo"] = 100 * (np.exp(t.lo) - 1)
        t["pct_hi"] = 100 * (np.exp(t.hi) - 1)
        other.append(t)
    other = pd.concat(other, ignore_index=True)
    other.to_csv(c.OUT / "h3_other_holidays.csv", index=False)
    print(other.round(3).to_string(), flush=True)

    fc = forecast_check()
    fc.to_csv(c.OUT / "h3_forecast.csv", index=False)
    print(fc.round(2).to_string(), flush=True)

    main_row = contrasts[
        contrasts["sample"].eq("all winters") & contrasts.outcome.eq("log_day_kw")
    ].iloc[0]
    summary = dict(
        window_rows=int(len(w)),
        sites=int(w.site_code.nunique()),
        winters=sorted(int(x) for x in w.winter.unique()),
        xmas_weekdays=int(w[w.xmas_weekday.eq(1)].date.nunique()),
        effects=effects.to_dict(orient="records"),
        contrast=main_row.to_dict(),
        contrasts=contrasts.to_dict(orient="records"),
        excess_share=share.to_dict(orient="records"),
        other_holidays=other.to_dict(orient="records"),
        forecast=fc.to_dict(orient="records"),
    )
    (c.OUT / "h3_summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
