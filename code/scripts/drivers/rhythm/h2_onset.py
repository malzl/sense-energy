"""H2  Plant timing: the morning start-up comes earlier after colder nights.

Hypothesis (stated before the test): the morning ramp onset is earlier after colder nights
(ERA5 overnight minimum, 21:00-06:00 local).

Onset of a site-day (local clock): night base = mean kW 01:00-04:00, day level = mean kW
10:00-14:00, amplitude A = day level - base (days with A below 10% of the base are flat and
have no onset). The onset is the first time from 04:00 to 11:30 at which import reaches
base + 0.3 A and stays there for the next half-hour; the crossing is interpolated between
half-hour midpoints. Alternative measures: base + 0.5 A (half-rise) and base + 10%.

Primary test: onset (minutes after midnight) on the overnight minimum with site x month and
site x weekday effects and the local sunrise time as a control; Driscoll-Kraay errors (dates,
14-day lag); weekdays and weekends apart, sites with and without on-site generation (CHP) apart.
Second checks: the next night's minimum as a placebo (it cannot cause today's start-up); the two
alternative measures; split halves of the record.

Clock or optimum start: for each site, the spread of its weekday onsets (interquartile range)
and its own slope (Newey-West, one site). Clock changes: a building-management schedule on the
local clock keeps its local onset across a change; one on GMT moves it by an hour.

Writes results/experiments/drivers/rhythm/h2_*.csv and h2_summary.json.
"""

import json

import common as c
import numpy as np
import pandas as pd

NIGHT = range(2, 8)  # 01:00-04:00
DAY = range(20, 28)  # 10:00-14:00
SEARCH = range(8, 23)  # 04:00-11:30 (needs the next half-hour too)
MEASURES = {"onset": ("amp", 0.3), "half_rise": ("amp", 0.5), "base_10": ("base", 0.10)}


def onsets(cube):
    """Onset minutes (local) for every (date, site) and each measure."""
    base = np.nanmean(cube[:, list(NIGHT), :], axis=1)
    base_n = np.isfinite(cube[:, list(NIGHT), :]).sum(axis=1)
    day = np.nanmean(cube[:, list(DAY), :], axis=1)
    day_n = np.isfinite(cube[:, list(DAY), :]).sum(axis=1)
    amp = day - base
    ok = (base_n >= 5) & (day_n >= 6) & (base > 0) & (amp >= 0.10 * base)
    mid = np.arange(48) * 30 + 15
    out = {"base": base, "day": day, "amp": amp, "ok": ok}
    window = cube[:, SEARCH.start - 1 : SEARCH.stop + 1, :]
    complete = np.isfinite(window).all(axis=1)
    for name, (kind, k) in MEASURES.items():
        thr = base + k * (amp if kind == "amp" else base)
        res = np.full(base.shape, np.nan)
        found = np.zeros(base.shape, bool)
        for h in SEARCH:
            hit = (cube[:, h, :] >= thr) & (cube[:, h + 1, :] >= thr) & ~found
            prev, now = cube[:, h - 1, :], cube[:, h, :]
            frac = np.clip((thr - prev) / np.where(now > prev, now - prev, np.nan), 0, 1)
            t = mid[h - 1] + 30 * np.where(np.isfinite(frac), frac, 1.0)
            res = np.where(hit, t, res)
            found |= hit
        res = np.where(ok & complete & (thr < day), res, np.nan)
        # A crossing in the first search slot may have started before 04:00: treat as no onset.
        res = np.where(res <= mid[SEARCH.start - 1], np.nan, res)
        out[name] = res
    return out


def overnight_min(t_hourly, dates):
    """Minimum 2 m temperature from 21:00 local the evening before to 06:00 local."""
    local = t_hourly.index.tz_convert(c.TZ).tz_localize(None)
    hour = local.hour
    night_of = (local + pd.Timedelta(hours=3)).normalize()  # 21:00 d-1 -> date d
    sel = (hour >= 21) | (hour < 6)
    tmin = t_hourly[sel].groupby(night_of[sel]).min()
    return tmin.reindex(dates)


def build():
    kw = c.load_kw()
    sites = c.site_table()
    sites = sites[sites.supply_ok & sites.site_code.isin(kw.columns)]
    enough = kw[sites.site_code].notna().mean().ge(0.3)
    sites = sites[enough.to_numpy()].reset_index(drop=True)
    kw = kw[sites.site_code]
    cube, dates, cols = c.day_slot_cube(kw)
    on = onsets(cube)
    th = c.hourly_temperature(cols)
    tmin = overnight_min(th, dates)
    tmin_next = tmin.shift(-1)
    rise, _ = c.sun_times(dates, sites.latitude.to_numpy(), sites.longitude.to_numpy())
    rise_local = rise + c.utc_offset_minutes(dates)[:, None]
    nd, ns = len(dates), len(cols)
    frame = pd.DataFrame(
        {
            "date": np.repeat(dates, ns),
            "site_code": np.tile(cols, nd),
            "tmin": tmin.to_numpy().ravel(),
            "tmin_next": tmin_next.to_numpy().ravel(),
            "sunrise": rise_local.ravel(),
            "base_kw": on["base"].ravel(),
            "day_kw": on["day"].ravel(),
            **{m: on[m].ravel() for m in MEASURES},
        }
    )
    meta = sites.set_index("site_code")
    frame["trust"] = frame.site_code.map(meta.trust)
    frame["chp"] = frame.site_code.map(meta.is_chp)
    frame["use"] = frame.site_code.map(meta["use"])
    hol = c.bank_holidays()
    dow = frame.date.dt.dayofweek
    frame["daytype"] = np.where(
        frame.date.isin(hol) | c.christmas_window(frame.date),
        "holiday",
        np.where(dow >= 5, "weekend", "weekday"),
    )
    frame["dow"] = dow
    frame["ym"] = frame.date.dt.strftime("%Y-%m")
    return frame, sites


def pooled(frame):
    rows = []
    specs = [
        ("onset", "tmin", "primary"),
        ("onset", "tmin + tmin_next", "placebo: next night"),
        ("half_rise", "tmin", "alternative: half-rise"),
        ("base_10", "tmin", "alternative: base + 10%"),
    ]
    for group, gmask in (
        ("no CHP", ~frame.chp),
        ("CHP", frame.chp),
        ("no CHP, acute inpatient", ~frame.chp & frame["use"].eq("acute inpatient")),
    ):
        for daytype in ("weekday", "weekend"):
            for y, x, role in specs:
                d = frame[gmask & frame.daytype.eq(daytype)].dropna(subset=[y, "tmin", "sunrise"])
                if x.endswith("next"):
                    d = d.dropna(subset=["tmin_next"])
                fit = c.dk_fit(d, f"{y} ~ {x} + sunrise | site_code^ym + site_code^dow")
                t = c.tidy(fit)
                for term in x.split(" + "):
                    r = t[t.term.eq(term)].iloc[0]
                    rows.append(
                        dict(
                            group=group,
                            daytype=daytype,
                            measure=y,
                            role=role,
                            term=term,
                            n=int(fit._N),
                            sites=int(d.site_code.nunique()),
                            **r.drop("term").to_dict(),
                        )
                    )
    # Split halves (weekdays, no CHP)
    for half, hm in (
        ("first half", frame.date < "2024-09-01"),
        ("second half", frame.date >= "2024-09-01"),
    ):
        d = frame[~frame.chp & frame.daytype.eq("weekday") & hm].dropna(
            subset=["onset", "tmin", "sunrise"]
        )
        fit = c.dk_fit(d, "onset ~ tmin + sunrise | site_code^ym + site_code^dow")
        r = c.tidy(fit, keep=["tmin"]).iloc[0]
        rows.append(
            dict(
                group="no CHP",
                daytype="weekday",
                measure="onset",
                role=f"split: {half}",
                term="tmin",
                n=int(fit._N),
                sites=int(d.site_code.nunique()),
                **r.drop("term").to_dict(),
            )
        )
    return pd.DataFrame(rows)


def per_site(frame):
    rows = []
    wk = frame[frame.daytype.eq("weekday")]
    for site, g in wk.groupby("site_code"):
        g = g.dropna(subset=["onset", "tmin", "sunrise"])
        row = dict(site_code=site, days=len(g), flat_share=np.nan)
        allday = frame[(frame.site_code == site) & frame.daytype.eq("weekday")]
        row["flat_share"] = float(allday.onset.isna().mean())
        if len(g) < 120:
            rows.append(row)
            continue
        q1, med, q3 = np.quantile(g.onset, [0.25, 0.5, 0.75])
        row.update(
            onset_median=med,
            onset_iqr=q3 - q1,
            within_30=float((np.abs(g.onset - med) <= 30).mean()),
        )
        try:
            fit = c.dk_fit(g, "onset ~ tmin + sunrise | ym + dow")
            r = c.tidy(fit, keep=["tmin"]).iloc[0]
            row.update(slope=r.estimate, slope_se=r.se, slope_lo=r.lo, slope_hi=r.hi)
        except Exception as exc:  # noqa: BLE001
            print(site, "slope failed", exc)
        rows.append(row)
    out = pd.DataFrame(rows)
    meta = frame.drop_duplicates("site_code").set_index("site_code")
    for col in ("trust", "chp", "use"):
        out[col] = out.site_code.map(meta[col])
    return out


def clock_shift(frame):
    """Local onset after minus before each clock change (weekdays, 10 either side), aligned so
    that +60 means the schedule stayed on GMT and 0 means it follows the local clock."""
    changes = c.clock_changes()
    wk = frame[frame.daytype.eq("weekday")]
    rows = []
    for _, ch in changes.iterrows():
        t = (wk.date - ch.change_day).dt.days
        before = wk[(t < 0) & (t >= -14)].groupby("site_code").onset.median()
        after = wk[(t > 0) & (t <= 14)].groupby("site_code").onset.median()
        sign = 1 if ch.kind == "spring" else -1
        shift = (after - before) * sign
        for site, v in shift.dropna().items():
            rows.append(dict(site_code=site, change=ch.change_day, kind=ch.kind, shift=v))
    return pd.DataFrame(rows)


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    frame, sites = build()
    frame.to_parquet(c.CACHE / "h2_site_days.parquet", index=False)
    print(frame.describe().T, flush=True)
    res = pooled(frame)
    res.to_csv(c.OUT / "h2_pooled.csv", index=False)
    print(res.round(3).to_string(), flush=True)
    ps = per_site(frame)
    ps.to_csv(c.OUT / "h2_sites.csv", index=False)
    cs = clock_shift(frame)
    cs.to_csv(c.OUT / "h2_clock_shift.csv", index=False)
    site_shift = cs.groupby("site_code")["shift"].median().rename("clock_shift")
    ps = ps.merge(site_shift, on="site_code", how="left")
    ps.to_csv(c.OUT / "h2_sites.csv", index=False)

    good = ps.dropna(subset=["slope"]).reset_index(drop=True)
    nochp = good[~good.chp.astype(bool)].reset_index(drop=True)
    fixed = nochp.onset_iqr <= 60
    moves = nochp.slope_lo > 0
    lo_hi = c.trust_bootstrap(
        nochp,
        lambda x: [
            x.slope.median(),
            (x.onset_iqr <= 60).mean(),
            (x.slope_lo > 0).mean(),
            x.onset_iqr.median(),
        ],
    )
    shifted = ps.dropna(subset=["clock_shift"]).reset_index(drop=True)
    sh_ci = c.trust_bootstrap(
        shifted, lambda x: [x.clock_shift.median(), (x.clock_shift >= 30).mean()]
    )
    summary = dict(
        sites=int(frame.site_code.nunique()),
        weekday_site_days_with_onset=int(frame[frame.daytype.eq("weekday")].onset.notna().sum()),
        pooled=res.to_dict(orient="records"),
        per_site_sites=int(len(nochp)),
        per_site_slope_median=float(nochp.slope.median()),
        per_site_slope_median_ci=lo_hi[:, 0].tolist(),
        fixed_share=float(fixed.mean()),
        fixed_share_ci=lo_hi[:, 1].tolist(),
        fixed_n=int(fixed.sum()),
        moves_share=float(moves.mean()),
        moves_share_ci=lo_hi[:, 2].tolist(),
        moves_n=int(moves.sum()),
        later_when_cold_n=int((nochp.slope_hi < 0).sum()),
        iqr_median=float(nochp.onset_iqr.median()),
        iqr_median_ci=lo_hi[:, 3].tolist(),
        onset_median_of_sites=float(nochp.onset_median.median()),
        clock_sites=int(len(shifted)),
        clock_shift_median=float(shifted.clock_shift.median()),
        clock_shift_median_ci=sh_ci[:, 0].tolist(),
        clock_gmt_share=float((shifted.clock_shift >= 30).mean()),
        clock_gmt_share_ci=sh_ci[:, 1].tolist(),
        clock_gmt_n=int((shifted.clock_shift >= 30).sum()),
    )
    (c.OUT / "h2_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "pooled"}, indent=1, default=float))


if __name__ == "__main__":
    main()
