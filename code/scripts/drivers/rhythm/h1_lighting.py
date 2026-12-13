"""H1  Lighting follows darkness.

Hypothesis (stated before the test): at a fixed local clock time in the late afternoon or
evening, import is higher when that time falls after sunset than before it.

Primary test (seasonal drift). For every site and day, each half-hour from 15:00 to 21:00 local
is expressed as the reading minus the same day's mean from 11:00 to 14:00 local (always in
daylight), in % of the site's mean import. Its distance from sunset (minutes; NOAA equations at
the site) drifts through the year at a fixed clock time, so an event study on 20-minute bins of
"minutes from sunset" with site x half-hour x day-type effects separates darkness from the
clock schedule. Controls: the half-hour's ERA5 temperature (heating and cooling degrees, with
slopes for each half-hour). Driscoll-Kraay errors (dates, 14-day lag). Lighting step: mean of
the bins +60 to +120 minutes minus the bins -120 to -60 minutes.

Second check (clock changes). The same clock time gains or loses an hour of daylight overnight
while the operating schedule (on the local clock: see ``common`` on time stamps) stays. For each
site and clock change: weekday profile (same z) in the 14 days after minus the 14 days before;
the same difference around a placebo date five weeks earlier removes the seasonal drift. The
"flip band" holds the half-hours whose midpoint moves across sunset + 30 min (evening) or
sunrise - 30 min (morning) at the change; the sign-aligned mean of the real-minus-placebo
difference over the band is the effect of darkness. Local contrast (added after the first run
showed drift outside the band): the same minus the mean of the four half-hours on the dark side
of the band. Trust bootstrap, 3,999 draws.

On-site solar panels (PV) produce the same signature (less PV at a clock time that moves into
darkness), so sites with solar in any estates return are kept apart: the main sample has none;
the solar sites serve as a positive control.

Size: each site's darkness step in kW (after sunset + 45 min against before sunset - 45 min),
in W for each m2 of floor area, and against the 63 kWh/m2 a year lighting benchmark (7.2 W/m2
on average, Morgenstern et al. 2016).

Sample: sites without on-site generation (CHP), whole supply; bank holidays and 24 Dec-1 Jan
out. Writes results/experiments/drivers/rhythm/h1_*.csv and h1_summary.json.
"""

import json

import common as c
import numpy as np
import pandas as pd

REF_SLOTS = range(22, 28)  # 11:00-14:00 local
EVENING = range(30, 42)  # 15:00-21:00 local
BIN = 20
EDGE = 240
WINDOW = 14
PLACEBO_DAYS = 35
TRUSTS = {}


def build_panel():
    kw = c.load_kw()
    sites = c.site_table()
    sites = sites[~sites.is_chp & sites.supply_ok & sites.site_code.isin(kw.columns)]
    enough = kw[sites.site_code].notna().mean().ge(0.3).to_numpy()
    sites = sites[enough].reset_index(drop=True)
    kw = kw[sites.site_code]
    cube, dates, cols = c.day_slot_cube(kw)
    t = c.slot_temperature(c.hourly_temperature(cols), kw.index)
    tcube, _, _ = c.day_slot_cube(t)
    rise, sset = c.sun_times(dates, sites.latitude.to_numpy(), sites.longitude.to_numpy())
    off = c.utc_offset_minutes(dates)[:, None]
    mean_kw = np.nanmean(cube, axis=(0, 1))
    ref = np.nanmean(cube[:, list(REF_SLOTS), :], axis=1)
    ref = np.where(np.isfinite(cube[:, list(REF_SLOTS), :]).sum(axis=1) >= 5, ref, np.nan)
    dow = dates.dayofweek.to_numpy()
    return dict(
        cube=cube,
        tcube=tcube,
        dates=dates,
        sites=sites,
        mean_kw=mean_kw,
        ref=ref,
        z=100 * (cube - ref[:, None, :]) / mean_kw[None, None, :],
        rise=rise + off,  # minutes after local midnight
        set=sset + off,
        bad_day=dates.isin(c.bank_holidays()) | c.christmas_window(dates),
        daytype=np.where(dow == 5, "sat", np.where(dow == 6, "sun", "wkd")),
    )


def long_frame(p, slots, site_mask):
    nd, _, ns = p["cube"].shape
    keep_site = np.asarray(site_mask)
    rows = []
    for h in slots:
        mid = h * 30 + 15
        frame = pd.DataFrame(
            {
                "di": np.repeat(np.arange(nd), ns),
                "si": np.tile(np.arange(ns), nd),
                "slot": h,
                "z": p["z"][:, h, :].ravel(),
                "dkw": (p["cube"][:, h, :] - p["ref"]).ravel(),
                "temp": p["tcube"][:, h, :].ravel(),
                "m_set": (mid - p["set"]).ravel(),
            }
        )
        ok = np.repeat(~p["bad_day"], ns) & np.tile(keep_site, nd)
        rows.append(frame[ok & np.isfinite(frame.z) & np.isfinite(frame.temp)])
    d = pd.concat(rows, ignore_index=True)
    d["date"] = p["dates"][d.di.to_numpy()]
    d["site_code"] = p["sites"].site_code.to_numpy()[d.si.to_numpy()]
    d["daytype"] = p["daytype"][d.di.to_numpy()]
    d["hdd"] = np.maximum(14 - d.temp, 0)
    d["cdd"] = np.maximum(d.temp - 20, 0)
    return d


def event_study(d, label):
    d = d.assign(bin=np.clip(np.floor(d.m_set / BIN) * BIN, -EDGE, EDGE - BIN).astype(int))
    fit = c.dk_fit(
        d,
        f"z ~ i(bin, ref={-EDGE}) + i(slot, hdd) + i(slot, cdd) | site_code^slot^daytype",
        panel=("site_code", "slot"),
    )
    t = c.tidy(fit)
    t = t[t.term.str.startswith("bin::")].copy()
    t["bin"] = t.term.str.split("::").str[1].astype(int)
    base = dict(term="ref", estimate=0.0, se=0.0, lo=0.0, hi=0.0, bin=-EDGE)
    t = pd.concat([t, pd.DataFrame([base])]).sort_values("bin")
    w = {f"bin::{b}": 1 / 3 for b in range(60, 120, BIN)}
    w.update({f"bin::{b}": -1 / 3 for b in range(-120, -60, BIN)})
    step = c.contrast(fit, w)
    t["sample"] = label
    return t, dict(sample=label, rows=int(fit._N), sites=int(d.site_code.nunique()), **step)


def site_steps(d):
    """Each site's darkness step in kW: after sunset + 45 min against before sunset - 45 min."""
    d = d[(d.m_set >= 45) | (d.m_set <= -45)].assign(dark=lambda x: (x.m_set >= 45).astype(int))
    fit = c.dk_fit(
        d,
        "dkw ~ i(site_code, dark) + i(slot, hdd) + i(slot, cdd) | site_code^slot^daytype",
        panel=("site_code", "slot"),
    )
    t = c.tidy(fit)
    t = t[t.term.str.startswith("site_code::")].copy()
    t["site_code"] = t.term.str.split("::").str[1].str.rsplit(":", n=1).str[0]
    t = t.rename(columns={"estimate": "step_kw", "se": "step_kw_se"})
    return t[["site_code", "step_kw", "step_kw_se"]]


# ------------------------------------------------------------------------------------------
# Clock changes: site-level real-minus-placebo differences
# ------------------------------------------------------------------------------------------


def window_days(p, centre):
    t = (p["dates"] - centre).days.to_numpy()
    wk = (p["daytype"] == "wkd") & ~p["bad_day"]
    return wk & (t < 0) & (t >= -WINDOW), wk & (t > 0) & (t <= WINDOW)


def window_profile(p, centre):
    """Weekday z profile after minus before ``centre`` (48 slots x sites), 14 days each side."""
    before, after = window_days(p, centre)
    zb = np.nanmean(p["z"][before], axis=0)
    za = np.nanmean(p["z"][after], axis=0)
    nb = np.isfinite(p["z"][before]).sum(axis=0)
    na = np.isfinite(p["z"][after]).sum(axis=0)
    return np.where((nb >= 6) & (na >= 6), za - zb, np.nan)


def flip_band(p, centre):
    """+1 where a half-hour becomes darker at the change, -1 lighter, 0 otherwise (48 x sites)."""
    before, after = window_days(p, centre)
    mid = (np.arange(48) * 30 + 15)[:, None]

    def dark(rows):
        eve = mid >= p["set"][rows].mean(axis=0)[None, :] + 30
        mor = mid <= p["rise"][rows].mean(axis=0)[None, :] - 30
        return eve.astype(int) + mor.astype(int)

    return dark(after) - dark(before)


def clock_tables(p):
    changes = c.clock_changes()
    rows, slots = [], []
    codes = p["sites"].site_code.to_numpy()
    for e, ch in changes.iterrows():
        real = window_profile(p, ch.change_day)
        plc = window_profile(p, ch.change_day - pd.Timedelta(days=PLACEBO_DAYS))
        band = flip_band(p, ch.change_day)
        for part, sl in (("morning", slice(0, 24)), ("evening", slice(24, 48))):
            b = band[sl]
            for j, site in enumerate(codes):
                m = b[:, j] != 0
                if not m.any():
                    continue
                diff = real[sl][:, j] - plc[sl][:, j]
                # Local contrast: the four half-hours on the dark side of the band (dark both
                # before and after the change) carry the non-light drift of the evening/night.
                idx = np.flatnonzero(m)
                if part == "evening":
                    near = np.arange(idx.max() + 1, min(idx.max() + 5, 24))
                else:
                    near = np.arange(max(idx.min() - 4, 0), idx.min())
                near_mean = np.nanmean(diff[near]) if np.isfinite(diff[near]).any() else np.nan
                vals = {
                    "effect": diff[m] * b[m, j],
                    "effect_local": (diff[m] - near_mean) * b[m, j],
                    "real_only": real[sl][m, j] * b[m, j],
                    "placebo_only": plc[sl][m, j] * b[m, j],
                }
                rows.append(
                    dict(
                        site_code=site,
                        event=e,
                        kind=ch.kind,
                        part=part,
                        band_slots=int(m.sum()),
                        **{
                            k: (np.nanmean(v) if np.isfinite(v).any() else np.nan)
                            for k, v in vals.items()
                        },
                    )
                )
        n = len(codes)
        slots.append(
            pd.DataFrame(
                {
                    "site_code": np.tile(codes, 48),
                    "event": e,
                    "kind": ch.kind,
                    "slot": np.repeat(np.arange(48), n),
                    "real": real.ravel(),
                    "placebo": plc.ravel(),
                    "band": band.ravel(),
                }
            )
        )
    return pd.DataFrame(rows), pd.concat(slots, ignore_index=True)


def site_mean_ci(frame, value, groups=("part",)):
    """Mean over sites (each site's mean over events) with a trust bootstrap interval."""
    out = []
    for key, g in frame.groupby(list(groups)):
        s = g.groupby("site_code", as_index=False)[value].mean().dropna()
        s["trust"] = s.site_code.map(TRUSTS)
        lo, hi = c.trust_bootstrap(s, lambda x, v=value: x[v].mean())
        key = key if isinstance(key, tuple) else (key,)
        out.append(
            dict(
                **dict(zip(groups, key, strict=True)),
                sites=len(s),
                mean=s[value].mean(),
                lo=lo,
                hi=hi,
            )
        )
    return pd.DataFrame(out)


def slot_curves(slots):
    """Real-minus-placebo change by half-hour and kind (mean over sites, trust bootstrap)."""
    slots = slots.assign(diff=slots.real - slots.placebo)
    site = slots.groupby(["group", "kind", "slot", "site_code"], as_index=False)[
        ["diff", "band"]
    ].mean()
    out = []
    for (group, kind), g in site.groupby(["group", "kind"]):
        wide = g.pivot(index="site_code", columns="slot", values="diff").dropna(thresh=40)
        trusts = wide.index.map(TRUSTS).to_numpy()
        names = np.unique(trusts)
        idx = [np.flatnonzero(trusts == n) for n in names]
        rng = np.random.default_rng(c.SEED)
        arr = wide.to_numpy()
        boots = np.empty((c.DRAWS, arr.shape[1]))
        for b in range(c.DRAWS):
            pick = rng.choice(len(names), len(names))
            boots[b] = np.nanmean(arr[np.concatenate([idx[i] for i in pick])], axis=0)
        lo, hi = np.nanquantile(boots, [0.025, 0.975], axis=0)
        band = g.groupby("slot").band.mean().reindex(wide.columns)
        out.append(
            pd.DataFrame(
                {
                    "group": group,
                    "kind": kind,
                    "slot": wide.columns,
                    "sites": len(wide),
                    "diff": np.nanmean(arr, axis=0),
                    "lo": lo,
                    "hi": hi,
                    "band": band.to_numpy(),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def main():
    c.OUT.mkdir(parents=True, exist_ok=True)
    p = build_panel()
    sites = p["sites"]
    TRUSTS.update(sites.set_index("site_code").trust.to_dict())
    no_pv = ~sites.has_pv.to_numpy()
    print("sites", len(sites), "without solar", no_pv.sum(), flush=True)

    d = long_frame(p, EVENING, no_pv)
    curves, steps = [], []
    for label, part in (
        ("all days", d),
        ("weekdays", d[d.daytype.eq("wkd")]),
        ("weekends", d[~d.daytype.eq("wkd")]),
        ("first half", d[d.date < "2024-09-01"]),
        ("second half", d[d.date >= "2024-09-01"]),
    ):
        t, s = event_study(part, label)
        curves.append(t)
        steps.append(s)
        print(label, {k: round(v, 3) for k, v in s.items() if isinstance(v, float)}, flush=True)
    dpv = long_frame(p, EVENING, ~no_pv)
    t, s = event_study(dpv, "solar sites, all days")
    curves.append(t)
    steps.append(s)
    print("solar sites", {k: round(v, 3) for k, v in s.items() if isinstance(v, float)}, flush=True)
    pd.concat(curves).to_csv(c.OUT / "h1_event_study.csv", index=False)
    steps = pd.DataFrame(steps)
    steps.to_csv(c.OUT / "h1_steps.csv", index=False)

    ss = site_steps(d)
    meta = sites.set_index("site_code")
    ss["mean_kw"] = ss.site_code.map(pd.Series(p["mean_kw"], index=meta.index))
    for col in ("floor_m2", "trust", "use"):
        ss[col] = ss.site_code.map(meta[col])
    ss["step_pct"] = 100 * ss.step_kw / ss.mean_kw
    ss["w_m2"] = 1000 * ss.step_kw / ss.floor_m2
    ss["mean_w_m2"] = 1000 * ss.mean_kw / ss.floor_m2
    bench = 63 * 1000 / 8760  # W/m2: 63 kWh/m2 a year spread over the year
    ss["share_of_benchmark"] = ss.w_m2 / bench
    ss.to_csv(c.OUT / "h1_site_steps.csv", index=False)

    # Clock changes
    bands, slots = clock_tables(p)
    pv_of = meta.has_pv
    bands["group"] = np.where(bands.site_code.map(pv_of), "solar", "no solar")
    slots["group"] = np.where(slots.site_code.map(pv_of), "solar", "no solar")
    bands.to_csv(c.OUT / "h1_clock_bands.csv", index=False)
    rows = []
    for value in ("effect", "effect_local", "real_only", "placebo_only"):
        for groups in (("group", "part"), ("group",)):
            r = site_mean_ci(bands, value, groups=groups)
            if "part" not in r:
                r["part"] = "both"
            r["value"] = value
            rows.append(r)
    for kind in ("spring", "autumn"):
        r = site_mean_ci(bands[bands.kind.eq(kind)], "effect", groups=("group",))
        r["part"] = f"both, {kind}"
        r["value"] = "effect"
        rows.append(r)
    clock = pd.concat(rows, ignore_index=True)
    clock.to_csv(c.OUT / "h1_clock_effects.csv", index=False)
    print(clock.round(2).to_string(), flush=True)
    slot_curves(slots).to_csv(c.OUT / "h1_clock_slots.csv", index=False)

    valid = ss.dropna(subset=["step_pct"]).reset_index(drop=True)
    area = valid.dropna(subset=["w_m2"]).query("floor_m2 > 500").reset_index(drop=True)
    lo_hi = c.trust_bootstrap(
        valid, lambda x: [x.step_pct.median(), x.step_kw.median(), x.step_pct.mean()]
    )
    a_lo_hi = c.trust_bootstrap(
        area, lambda x: [x.w_m2.median(), x.share_of_benchmark.median()], seed=c.SEED + 1
    )
    summary = dict(
        sites=int(d.site_code.nunique()),
        solar_sites=int(dpv.site_code.nunique()),
        rows=int(len(d)),
        steps=steps.to_dict(orient="records"),
        site_step_pct_median=float(valid.step_pct.median()),
        site_step_pct_median_ci=lo_hi[:, 0].tolist(),
        site_step_kw_median=float(valid.step_kw.median()),
        site_step_kw_median_ci=lo_hi[:, 1].tolist(),
        site_step_pct_mean=float(valid.step_pct.mean()),
        site_step_pct_mean_ci=lo_hi[:, 2].tolist(),
        sites_positive_significant=int(((valid.step_kw - 1.96 * valid.step_kw_se) > 0).sum()),
        sites_negative_significant=int(((valid.step_kw + 1.96 * valid.step_kw_se) < 0).sum()),
        area_sites=int(len(area)),
        w_m2_median=float(area.w_m2.median()),
        w_m2_median_ci=a_lo_hi[:, 0].tolist(),
        benchmark_w_m2=bench,
        share_of_benchmark_median=float(area.share_of_benchmark.median()),
        share_of_benchmark_median_ci=a_lo_hi[:, 1].tolist(),
        clock=clock.to_dict(orient="records"),
    )
    (c.OUT / "h1_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "clock"}, default=float))


if __name__ == "__main__":
    main()
