"""Issued-weather arm (protocol H6): temperature covariates for Chronos-3 and LightGBM, scores.

    W=code/scripts/hospital_forecast_v2/weather.py F=code/scripts/hospital_forecast_v2/foundation.py
    .venv/bin/python $W build --set test --lead 1 2    # issued inputs, test cases
    .venv/bin/python $W clim --set test --lead 1       # placebo inputs (asserts the existing file)
    .venv/bin/python $W confirm-set                    # inputs/confirm.parquet (Y2, lead 1)
    .venv/bin/python $W build --set confirm --lead 1
    .venv/bin/python $W clim --set confirm --lead 1
    .venv/bin/python $W trees                          # inputs/temperature_cases_d01.npz
    CUDA_VISIBLE_DEVICES=1 /home/malzn/fm-envs/chronos3/bin/python $F --set test --lead 1 \
        --arm large:32768:temp large:32768:tempclim    # likewise --set confirm, plus the flag arm
    .venv/bin/python $W score      # temp - flag, test        -> weather/paired_temp_vs_flag.*
    .venv/bin/python $W placebo    # temp - tempclim, test    -> weather/paired_tempclim.*
    .venv/bin/python $W confirm    # both contrasts on Y2     -> weather/paired_confirm.*

Source. One product for past and future: the ECMWF IFS ENS control (member 0) of the 00 UTC run,
TIGGE archive (code/data/interim/forecast_tigge_ens.parquet, 0-72 h in 6 h steps, 0.5 degree),
read through the archived lookup horizon_weather.archive() and interpolated linearly in time.
Every value is placed at the true UTC instant of its wall-clock slot (panel ``utc``), never at
the stored label (``wall``).

past   (panel rows x 77 sites): the free-running issued series. The 48 slots of local day d
       carry the control of the 00 UTC run on d-1 (steps 23-47.5 h): the day-ahead path a 16:30
       issue on d-1 had for day d, chained day by day. Short gaps (up to 6 h) are interpolated in
       true UTC time; coverage is reported.
future (cases x horizon): the control of the 00 UTC run on the issue date at the true UTC of
       steps last+1 ... first+47 (15.5-47.5 h at lead 1, up to 71.5 h at lead 2), disseminated
       8 h after 00 UTC and so before the 16:30 local issue. Cases follow
       foundation.case_frame(set, lead). A case without a complete path takes, at each missing
       step, the past value of the same wall slot on the latest earlier day before the issue,
       and is flagged (``complete`` = False); the comparison uses complete cases only.

Why not the thermal files. issued_temp_YYYY holds the same day-ahead chain from the ECMWF open-data
mirror (0.25/0.4 degree grid): same model, different grid, so a site's past and future would come
from different grid points. issued_free_running_YYYY and obs_free_running_YYYY are not outdoor
temperature: they are the output of a one-zone free-running building model (indoor temperature
with lag and internal gains, missing where floor geometry is unknown). observed_temp_YYYY is a
station blend (a different source from the future path). observed_temp serves here only to
verify the clock of the series.

Placebo (``tempclim``). Every past and future value is replaced by the site's climatology of the
past series: mean at the same wall slot and leap-calendar day of year, pooled over a centred
31-day window in day of year (wrapping at the year end), leave-own-year-out. Years run June to May
(Y0 = Dec 2022-May 2023, Y1, Y2, Y3 = Jun 2025-May 2026); a case whose target day lies in Yk gets
the climatology of all other years, applied to its whole past and future. For the test set (Y3)
this equals the climatology of dates <= 2025-05-31, the rule of the first placebo run (asserted).

Case sets. ``test``: eligible test cases. ``confirm``: every eligible lead-1 case with a target
day in Y2 (2024-06-01 to 2025-05-31), inputs/confirm.parquet, built here with the construction of
build_panel.py (checked against cases/d01.parquet; adds the gap days 2025-03-31 and 2025-05-31).

Tree inputs, inputs/temperature_cases_d01.npz (lead 1, every row of cases/d01.parquet, file order):
    future        rows x 48   issued value at the 48 target-day slots (issue-date 00 UTC control
                              at the true UTC of each slot; fallback as above)
    future_clim   rows x 48   placebo value at those slots, climatology excluding the row's year
    complete      rows        issued future path complete (no fallback used)
    issued_mean   rows        mean of ``future``; pre7_mean: mean of ``past`` over the 336 slots
                              up to the issue reading (warm-up class: difference >= 3 C)
    year          rows        June-May year index k of the target day (0..3)
    past          panel rows x 77 sites  the free-running issued series
    past_clim     4 x panel rows x 77    placebo past excluding year k; row r uses
                                         past_clim[year[r]]
    years         labels of k; j, day, first, last: keys and panel rows of each case row
The test rows reproduce the Chronos-3 inputs exactly (asserted).

Score. Paired scaled WIS (score.Panel.paired, 14-day blocks, 3,999 draws; 7 and 28 days for the
overall row) on cases with a complete issued future path: overall, by target-day season (Jun-Sep,
Oct-Mar, Apr-May) and for warm-up days (issued target-day mean at least 3 C above the mean of the
past series over the 336 slots up to the issue reading). Scope: lead 1 only (lead 2 dropped for
GPU time, a recorded protocol deviation); test inputs are built for leads 1 and 2.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from common import DATA, OUT, TZ, load_panel, true_utc

HOUR = 3_600_000_000_000
DAY = 24 * HOUR
MAX_GAP = 12  # slots (6 h) filled by time interpolation
WARM_UP = 3.0  # degrees C above the 7-day pre-issue mean
SEASONS = {"Jun-Sep": (6, 7, 8, 9), "Oct-Mar": (10, 11, 12, 1, 2, 3), "Apr-May": (4, 5)}
DEST = OUT / "weather"
ARM, REF = "large_c32768_temp", "large_c32768_flag"
PLACEBO = "large_c32768_tempclim"
CLIM_END = "2025-05-31"  # last pre-test local date in the placebo climatology
YEARS = [
    "Y0 Dec 2022-May 2023",
    "Y1 Jun 2023-May 2024",
    "Y2 Jun 2024-May 2025",
    "Y3 Jun 2025-May 2026",
]  # June-May years of target (and history) dates
CONFIRM = ("2024-06-01", "2025-05-31")  # confirmation year Y2 (target days, lead 1)
CLIM_RULE = (
    "leave-own-year-out: site mean of the past series at the same wall slot and leap-calendar "
    "day of year over the local dates of all June-May years except the case's target-day year, "
    "pooled over a centred 31-day window in day of year (wrapping at the year end); every past "
    "and future value replaced by it"
)
CLIM_HALF = 15  # centred 31-day window in day of year


def cube_for(roster):
    from horizon_weather import archive

    start, sites, cube = archive()
    ix = sites.get_indexer(roster.sort_values("j").site)
    if (ix < 0).any():
        raise ValueError("roster sites missing from the TIGGE archive")
    return start, cube[:, ix]  # runs x 77 sites (panel column order) x 13 steps (0..72 h)


def interpolate(start, cube, run, t, j):
    """Control of run (UTC midnight, ns) at instants t (ns), sites j; NaN outside the archive."""
    run, t, j = np.broadcast_arrays(run, t, j)
    ns = t - run
    ri = (run - start) // DAY
    left = ns // (6 * HOUR)
    frac = (ns % (6 * HOUR)) / (6 * HOUR)
    right = left + (frac > 0)
    ok = (ri >= 0) & (ri < cube.shape[0]) & (left >= 0) & (right < cube.shape[2])
    out = np.full(t.shape, np.nan, dtype="float64")
    lo = cube[ri[ok], j[ok], left[ok]]
    hi = cube[ri[ok], j[ok], right[ok]]
    out[ok] = lo + frac[ok] * (hi - lo)
    return out


def chain(start, cube, a):
    """Free-running issued series on the panel grid: local day d from the 00 UTC run of d-1."""
    wall = a["wall"]
    run = (wall - wall % DAY - DAY)[:, None]
    j = np.arange(cube.shape[1])[None, :]
    return interpolate(start, cube, run, a["utc"][:, None], j)


def fill_gaps(x, utc):
    """Interpolate NaN runs of at most MAX_GAP slots in true UTC time; count what is left."""
    x = x.copy()
    short = long = 0
    for j in range(x.shape[1]):
        bad = ~np.isfinite(x[:, j])
        if not bad.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2], strict=True):
            if e - s <= MAX_GAP and s > 0 and e < len(x):
                x[s:e, j] = np.interp(utc[s:e], utc[[s - 1, e]], x[[s - 1, e], j])
                short += e - s
            else:
                long += e - s
    return x, short, long


def season_of(days):
    m = pd.DatetimeIndex(days).month
    out = np.full(len(m), "", dtype=object)
    for name, months in SEASONS.items():
        out[np.isin(m, months)] = name
    return out


def thermal(prefix, roster, index):
    frame = pd.concat(
        [
            pd.read_parquet(p, columns=list(roster.sort_values("j").site))
            for p in sorted((DATA / "interim/thermal").glob(f"{prefix}_20*.parquet"))
        ]
    )
    frame.index = frame.index.tz_convert("UTC").tz_localize(None)
    return frame[~frame.index.duplicated()].reindex(pd.to_datetime(index)).to_numpy("float64")


def knot_timing(start, cube, stations, months):
    """Match of the control's own 6 h values with stations shifted by -3 ... +3 h.

    Daily anomalies of the run d-1 values at 00, 06, 12 and 18 UTC of day d (steps 24-42 h)
    against the station blend at the same UTC instants plus a shift. A true UTC clock matches
    best at zero shift in summer and winter alike; a wall-clock label would move summer by 60.
    """
    runs = start + DAY * np.arange(cube.shape[0])
    day = pd.DatetimeIndex(runs + DAY)
    sel = np.flatnonzero(np.isin(day.month, months) & (day >= "2023-01-01"))
    f = cube[sel][:, :, 4:8]
    f = f - f.mean(axis=2, keepdims=True)
    out = []
    for shift in range(-180, 181, 30):
        t = (runs[sel] + DAY)[:, None] + 6 * HOUR * np.arange(4)[None, :] + shift * 60 * 10**9
        o = stations.reindex(pd.to_datetime(t.ravel())).to_numpy("float64")
        o = o.reshape(len(sel), 4, -1).transpose(0, 2, 1)
        o = o - o.mean(axis=2, keepdims=True)
        g = np.isfinite(o) & np.isfinite(f)
        out.append(
            dict(
                shift_min=shift,
                r=float(np.corrcoef(f[g], o[g])[0, 1]),
                mae_c=float(np.mean(np.abs(f[g] - o[g]))),
            )
        )
    out = pd.DataFrame(out)
    return dict(
        best_shift_by_r=int(out.shift_min[out.r.idxmax()]),
        best_shift_by_mae=int(out.shift_min[out.mae_c.idxmin()]),
        r_at_minus60_0_plus60=[round(out.set_index("shift_min").r[s], 4) for s in (-60, 0, 60)],
    )


def verify(start, cube, a, roster, past):
    """Clock checks: panel map, station diurnal timing, control timing and the join itself."""
    utc, wall = a["utc"], a["wall"]
    sites = list(roster.sort_values("j").site)
    stations = pd.concat(
        [
            pd.read_parquet(p, columns=sites)
            for p in sorted((DATA / "interim/thermal").glob("observed_temp_20*.parquet"))
        ]
    )
    stations.index = stations.index.tz_convert("UTC").tz_localize(None)
    stations = stations[~stations.index.duplicated()]
    hour = pd.Series(stations.index.hour + stations.index.minute / 60, index=stations.index)
    seasons = {"Jun-Aug": (6, 7, 8), "Dec-Feb": (12, 1, 2)}
    checks = dict(panel_utc_equals_true_utc_of_wall=bool(np.array_equal(utc, true_utc(wall))))
    for name, months in seasons.items():
        s = stations[stations.index.month.isin(months)]
        prof = s.mean(axis=1).groupby(hour[s.index].to_numpy()).mean()
        # Knot rows of the past series: true UTC on a 6 h step; their wall-clock hours.
        rows = np.flatnonzero(
            np.isin(pd.DatetimeIndex(pd.to_datetime(wall)).month, months) & (utc % (6 * HOUR) == 0)
        )
        ri = (wall[rows] - wall[rows] % DAY - DAY - start) // DAY
        knot = cube[ri, :, (utc[rows] - (wall[rows] - wall[rows] % DAY - DAY)) // (6 * HOUR)]
        checks[name] = dict(
            station_daily_max_utc_hour=float(prof.idxmax()),
            station_daily_min_utc_hour=float(prof.idxmin()),
            control_vs_station_timing=knot_timing(start, cube, stations, months),
            past_knot_wall_hours=sorted({int(h) for h in (wall[rows] % DAY) // HOUR}),
            past_equals_control_at_knots=bool(np.allclose(past[rows], knot, atol=1e-4)),
        )
    issued = thermal("issued_temp", roster, utc)
    obs = thermal("observed_temp", roster, utc)
    d = past - issued
    site_bias = np.nanmean(d, axis=0)
    checks["past_vs_open_data_issued_temp"] = dict(
        overlap=float(np.isfinite(d).mean()),
        mae_c=float(np.nanmean(np.abs(d))),
        mean_diff_c=float(np.nanmean(d)),
        site_mean_diff_c_range=[float(site_bias.min()), float(site_bias.max())],
        corr=float(np.corrcoef(past[np.isfinite(d)], issued[np.isfinite(d)])[0, 1]),
    )
    checks["past_vs_station"] = dict(
        mae_c=float(np.nanmean(np.abs(past - obs))), mean_diff_c=float(np.nanmean(past - obs))
    )
    return checks


def sibling(name):
    """A module of this folder; the archive folder on sys.path has its own foundation and score."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        f"{name}_v2", Path(__file__).with_name(f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def case_frame(case_set, lead):
    return sibling("foundation").case_frame(case_set, lead)


def year_of(dates):
    """June-to-May year index of local dates: 0 = Y0 (Dec 2022-May 2023) ... 3 = Y3."""
    d = pd.DatetimeIndex(dates)
    return (d.year - (d.month < 6) - 2022).to_numpy()


def past_series(a, roster):
    """TIGGE cube for the roster and the free-running issued series on the panel grid."""
    assert (roster.j.to_numpy() == np.arange(len(roster))).all()
    start, cube = cube_for(roster)
    raw = chain(start, cube, a)
    past, short, long = fill_gaps(raw, a["utc"].astype("float64"))
    if long:
        raise ValueError(f"{long} past slots in gaps longer than {MAX_GAP} slots")
    return start, cube, raw, past, short


def issued_future(start, cube, a, past, cases, lead):
    """Issue-date 00 UTC control at the true UTC of steps last+1 ... first+47, with the fallback."""
    last, first, j = (cases[k].to_numpy() for k in ("last", "first", "j"))
    issue = pd.DatetimeIndex(cases.issue)
    issue_date = issue.normalize()
    assert (issue_date.asi8 == pd.DatetimeIndex(cases.day).asi8 - lead * DAY).all()
    assert (a["slot"][last] == 32).all() and (
        a["wall"][last] // DAY == issue_date.asi8 // DAY
    ).all()
    run = issue_date.asi8  # 00 UTC on the local issue date
    issue_utc = issue.tz_localize(TZ).tz_convert("UTC").asi8
    if np.any(run + 8 * HOUR > issue_utc):
        raise ValueError("00 UTC control had insufficient dissemination time")
    span = first + 48 - last - 1
    width = int(span.max())
    rows = np.minimum(last[:, None] + 1 + np.arange(width), len(a["utc"]) - 1)
    inside = np.arange(width)[None, :] < span[:, None]
    raw = interpolate(start, cube, run[:, None], a["utc"][rows], j[:, None])
    steps_h = (a["utc"][rows] - run[:, None]) / HOUR
    complete = np.isfinite(np.where(inside, raw, 0)).all(axis=1)
    # Fallback for missing steps: the past value of the same wall slot, latest day <= issue.
    back = rows - 48 * np.ceil((rows - last[:, None]) / 48).astype(int)
    future = np.where(np.isfinite(raw), raw, past[back, j[:, None]])
    future = np.where(inside, future, future[np.arange(len(cases)), span - 1][:, None])
    assert np.isfinite(future).all() and np.isfinite(past).all()
    target = (first - last - 1)[:, None] + np.arange(48)
    pre7 = np.array([past[k - 335 : k + 1, s].mean() for k, s in zip(last, j, strict=True)])
    return dict(
        raw=raw,
        future=future,
        complete=complete,
        inside=inside,
        width=width,
        steps_h=steps_h,
        target=target,
        issued_mean=np.take_along_axis(future, target, axis=1).mean(axis=1),
        pre7=pre7,
    )


def build(args):
    a, roster = load_panel()
    start, cube, raw, past, short = past_series(a, roster)
    report = dict(
        source="ECMWF IFS ENS control, 00 UTC run, TIGGE archive (forecast_tigge_ens.parquet), "
        "linear in time between 6 h steps, at the true UTC instant of each slot",
        past=dict(
            definition="free-running issued series: local day d from the 00 UTC run of d-1, "
            "steps 23-47.5 h",
            raw_coverage=float(np.isfinite(raw).mean()),
            short_gap_slots_filled=int(short),
            final_coverage=float(np.isfinite(past).mean()),
        ),
        leads={},
    )
    for lead in args.lead:
        cases = case_frame(args.set, lead)
        last, j = cases["last"].to_numpy(), cases.j.to_numpy()
        f = issued_future(start, cube, a, past, cases, lead)
        inside, steps_h, complete = f["inside"], f["steps_h"], f["complete"]
        DEST.mkdir(parents=True, exist_ok=True)
        dest = OUT / "inputs" / f"temperature_{args.set}_d{lead:02d}.npz"
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            past=past.astype("float32"),
            future=f["future"].astype("float32"),
            complete=complete,
            issued_mean=f["issued_mean"].astype("float32"),
            pre7_mean=f["pre7"].astype("float32"),
            j=j,
            day=cases.day.to_numpy(),
        )
        tmp.replace(dest)
        used = np.zeros(past.shape, bool)
        for k, s in zip(last, j, strict=True):
            used[max(0, k - 32767) : k + 1, s] = True
        report["leads"][f"d{lead:02d}"] = dict(
            cases=len(cases),
            horizon_steps=f["width"],
            future_step_hours=[float(steps_h[inside].min()), float(steps_h[inside].max())],
            complete_cases=int(complete.sum()),
            complete_fraction=float(complete.mean()),
            future_slot_coverage=float(np.isfinite(f["raw"][inside]).mean()),
            past_raw_coverage_in_used_history=float(np.isfinite(raw[used]).mean()),
            warm_up_cases=int((f["issued_mean"] - f["pre7"] >= WARM_UP).sum()),
        )
        print(
            f"d{lead:02d}: {len(cases)} cases, complete {complete.mean():.4f}, "
            f"steps {steps_h[inside].min():.1f}-{steps_h[inside].max():.1f} h",
            flush=True,
        )
    report["verification"] = verify(start, cube, a, roster, past)
    with open(DEST / f"inputs_{args.set}.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def doy_slot(a):
    """Leap-calendar day of year (29 February keeps its own position, 0..365) and wall slot."""
    wall = a["wall"]
    date = pd.DatetimeIndex(wall - wall % DAY)
    cum = np.cumsum([0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30])
    return cum[date.month.to_numpy() - 1] + date.day.to_numpy() - 1, a["slot"].astype(int)


def clim_table(past, a, exclude):
    """Slot x day-of-year x site climatology of the past series over all years except one.

    Mean over the local dates of the other June-May years, pooled over a centred 31-day window
    in day of year that wraps at the year end. ``past`` is the stored float32 series.
    """
    past = np.asarray(past, dtype="float32").astype("float64")
    doy, slot = doy_slot(a)
    keep = year_of(a["wall"] - a["wall"] % DAY) != exclude
    cell = doy[keep] * 48 + slot[keep]
    sums = np.stack(
        [
            np.bincount(cell, weights=past[keep, s], minlength=366 * 48)
            for s in range(past.shape[1])
        ],
        axis=1,
    ).reshape(366, 48, -1)
    counts = np.bincount(cell, minlength=366 * 48).reshape(366, 48, 1).astype("float64")
    window = np.arange(-CLIM_HALF, CLIM_HALF + 1)
    sums = sum(np.roll(sums, -k, axis=0) for k in window)
    counts = sum(np.roll(counts, -k, axis=0) for k in window)
    assert (counts > 0).all()
    return sums / counts, int(counts.min())


def clim(args):
    """Placebo inputs: every past and future value replaced by the climatology excluding the
    June-May year of the set's target days (leave-own-year-out). For the test set (Y3) this is
    the climatology of dates <= 2025-05-31; an existing file is asserted identical, not rewritten.
    """
    a, roster = load_panel()
    doy, slot = doy_slot(a)
    with np.load(OUT / "inputs" / f"temperature_{args.set}_d{args.lead[0]:02d}.npz") as f:
        past = f["past"]
    report = dict(definition=CLIM_RULE, leads={})
    for lead in args.lead:
        cases = case_frame(args.set, lead)
        years = np.unique(year_of(cases.day))
        assert len(years) == 1, "a case set must lie in one June-May year"
        table, fewest = clim_table(past, a, int(years[0]))
        placebo_past = table[doy, slot].astype("float32")
        last, first, j = (cases[k].to_numpy() for k in ("last", "first", "j"))
        with np.load(OUT / "inputs" / f"temperature_{args.set}_d{lead:02d}.npz") as f:
            issued, width = f["future"], f["future"].shape[1]
            assert (f["j"] == j).all() and (f["day"] == cases.day.to_numpy()).all()
        rows = np.minimum(last[:, None] + 1 + np.arange(width), len(a["wall"]) - 1)
        future = table[doy[rows], slot[rows], j[:, None]].astype("float32")
        assert np.isfinite(future).all() and np.isfinite(placebo_past).all()
        dest = OUT / "inputs" / f"temperature_clim_{args.set}_d{lead:02d}.npz"
        if dest.exists() and args.set == "test":
            with np.load(dest) as g:
                same = np.array_equal(g["past"], placebo_past) and np.array_equal(
                    g["future"], future
                )
            assert same, "leave-own-year-out placebo differs from the existing test placebo"
            status = "existing file asserted identical to the leave-own-year-out rule (kept)"
        else:
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, past=placebo_past, future=future, j=j, day=cases.day.to_numpy())
            tmp.replace(dest)
            status = "written"
        target = (first - last - 1)[:, None] + np.arange(48)
        gap = np.take_along_axis(issued - future, target, axis=1)
        report["leads"][f"d{lead:02d}"] = dict(
            cases=len(cases),
            excluded_year=YEARS[int(years[0])],
            min_dates_per_cell=fewest,
            file=status,
            issued_minus_clim_target_slot_mae_c=float(np.abs(gap).mean()),
            issued_minus_clim_target_day_mean_sd_c=float(gap.mean(axis=1).std()),
            past_minus_clim_mae_c=float(np.abs(past - placebo_past).mean()),
        )
    print(json.dumps(report, indent=2))
    return report


def confirm_set(args):
    """inputs/confirm.parquet: every eligible lead-1 case with a target day in Y2.

    Same construction as build_panel.py (first and last rows, eligibility, observed count,
    clock-change and holiday flags), checked against cases/d01.parquet on the days both hold;
    the two gap days between the splits (2025-03-31, 2025-05-31) are added.
    """
    from common import CLOCK_CHANGES, ISSUE_SLOT, bank_holidays, load_cases

    a, roster = load_panel()
    lead = 1
    days = pd.date_range(*CONFIRM)
    starts = a["slot"] == 0
    first_of_day = pd.Series(np.flatnonzero(starts), index=pd.DatetimeIndex(a["day"][starts]))
    first = first_of_day.reindex(days).to_numpy()
    last = first_of_day.reindex(days - pd.Timedelta(days=lead)).to_numpy() + ISSUE_SLOT
    assert np.all(first - last - 1 == 15 + 48 * (lead - 1))
    counts = np.vstack(
        [np.zeros((1, a["y"].shape[1]), np.int32), np.cumsum(np.isfinite(a["y"]), 0, np.int32)]
    )
    n = len(roster)
    frame = pd.DataFrame(
        {
            "day": np.repeat(days, n),
            "split": "confirm",
            "j": np.tile(np.arange(n), len(days)),
            "site": np.tile(roster.sort_values("j").site.to_numpy(), len(days)),
            "first": np.repeat(first, n),
            "last": np.repeat(last, n),
        }
    )
    lj, fj, jj = frame["last"].to_numpy(), frame["first"].to_numpy(), frame.j.to_numpy()
    week = counts[lj + 1, jj] - counts[lj - 335, jj]
    recent = counts[lj + 1, jj] - counts[lj - 47, jj]
    frame["eligible"] = (week >= 269) & (recent > 0)
    frame["observed"] = (counts[fj + 48, jj] - counts[fj, jj]).astype("int32")
    frame["clock_change"] = frame.day.isin(CLOCK_CHANGES)
    frame["holiday"] = frame.day.isin(bank_holidays())
    frame["weekday"] = frame.day.dt.dayofweek.astype("int32")
    frame["issue"] = frame.day - pd.Timedelta(days=lead) + pd.Timedelta(hours=16, minutes=30)
    frame["usable"] = True
    frame["lead"] = lead
    ref = load_cases(lead)
    both = frame.merge(ref[ref.day.between(*CONFIRM)], on=["day", "j"], suffixes=("", "_ref"))
    for col in (
        "site",
        "first",
        "last",
        "eligible",
        "observed",
        "clock_change",
        "holiday",
        "weekday",
        "issue",
    ):
        assert (both[col].to_numpy() == both[f"{col}_ref"].to_numpy()).all(), col
    added = sorted(set(days) - set(ref.day))
    out = frame[frame.eligible].reset_index(drop=True)
    out.to_parquet(OUT / "inputs" / "confirm.parquet", index=False)
    print(
        f"confirm: {len(days)} days ({len(both) // n} matched cases/d01.parquet, added "
        f"{[str(d.date()) for d in added]}), {len(out)} eligible of {len(frame)} cases, "
        f"clock-change days {sorted(str(d.date()) for d in out.day[out.clock_change].unique())}"
    )


def trees(args):
    """inputs/temperature_cases_d01.npz for the LightGBM arms: every row of cases/d01.parquet."""
    from common import load_cases

    lead = 1
    a, roster = load_panel()
    start, cube, raw, past, _ = past_series(a, roster)
    cases = load_cases(lead)
    f = issued_future(start, cube, a, past, cases, lead)
    target = f["target"]
    future = np.take_along_axis(f["future"], target, axis=1).astype("float32")
    raw48 = np.take_along_axis(f["raw"], target, axis=1)
    past32 = past.astype("float32")
    doy, slot = doy_slot(a)
    years = year_of(cases.day)
    tables = [clim_table(past32, a, k)[0] for k in range(len(YEARS))]
    past_clim = np.stack([t[doy, slot] for t in tables]).astype("float32")
    rows = cases["first"].to_numpy()[:, None] + np.arange(48)
    j = cases.j.to_numpy()
    future_clim = np.full(future.shape, np.nan, dtype="float32")
    for k, t in enumerate(tables):
        sel = years == k
        future_clim[sel] = t[doy[rows[sel]], slot[rows[sel]], j[sel, None]]
    assert np.isfinite(future_clim).all() and np.isfinite(past_clim).all()
    # The test rows must reproduce the Chronos-3 inputs exactly (issued and placebo).
    test = (cases.split.eq("test") & cases.eligible).to_numpy()
    with (
        np.load(OUT / "inputs" / "temperature_test_d01.npz") as g,
        np.load(OUT / "inputs" / "temperature_clim_test_d01.npz") as h,
    ):
        tt = target[test]
        assert np.array_equal(g["past"], past32)
        assert np.array_equal(np.take_along_axis(g["future"], tt, axis=1), future[test])
        assert np.array_equal(h["past"], past_clim[3])
        assert np.array_equal(np.take_along_axis(h["future"], tt, axis=1), future_clim[test])
    dest = OUT / "inputs" / f"temperature_cases_d{lead:02d}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        future=future,
        future_clim=future_clim,
        complete=f["complete"],
        issued_mean=f["issued_mean"].astype("float32"),
        pre7_mean=f["pre7"].astype("float32"),
        year=years.astype("int8"),
        past=past32,
        past_clim=past_clim,
        years=np.array(YEARS),
        j=j,
        day=cases.day.to_numpy(),
        first=cases["first"].to_numpy(),
        last=cases["last"].to_numpy(),
    )
    tmp.replace(dest)
    report = dict(file=str(dest.relative_to(OUT)), rows=len(cases), coverage={})
    for split, grp in cases.groupby("split"):
        sel = (cases.split == split).to_numpy()
        hist = np.zeros(past.shape, bool)
        for k, s in zip(cases["last"].to_numpy()[sel], j[sel], strict=True):
            hist[max(0, k - 335) : k + 1, s] = True
        report["coverage"][split] = dict(
            cases=int(sel.sum()),
            eligible=int(grp.eligible.sum()),
            future_complete_fraction=float(f["complete"][sel].mean()),
            future_target_slot_coverage=float(np.isfinite(raw48[sel]).mean()),
            fallback_cases=int((~f["complete"][sel]).sum()),
            past_raw_coverage_last_336_slots=float(np.isfinite(raw[hist]).mean()),
            years={YEARS[k]: int((years[sel] == k).sum()) for k in np.unique(years[sel])},
        )
    report["test_rows_match_chronos_inputs"] = True
    with open(DEST / "inputs_cases_d01.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


def paired_rows(lead, pairs, a, roster, case_set="test"):
    """Paired scaled-WIS rows for model pairs: overall (14, 7, 28-day blocks), seasons, warm-up."""
    v2 = sibling("score")
    cases = v2.test_cases(lead) if case_set == "test" else case_frame(case_set, lead)
    with np.load(OUT / "inputs" / f"temperature_{case_set}_d{lead:02d}.npz") as f:
        w = {k: f[k] for k in ("complete", "issued_mean", "pre7_mean", "j", "day")}
    assert (w["j"] == cases.j.to_numpy()).all() and (w["day"] == cases.day.to_numpy()).all()
    sub = f"d{lead:02d}" if case_set == "test" else f"{case_set}_d{lead:02d}"
    folder = OUT / "forecasts" / sub
    models = sorted({m for pair in pairs for m in pair})
    q = {m: np.load(folder / f"{m}.npy") for m in models}
    assert all(len(v) == len(cases) for v in q.values())
    season = season_of(cases.day)
    warm = w["issued_mean"] - w["pre7_mean"] >= WARM_UP
    groups = {"all": np.ones(len(cases), bool)}
    groups.update({f"season {k}": season == k for k in SEASONS})
    groups["warm-up (issued mean >= pre-issue 7-day mean + 3 C)"] = warm
    rows = []
    for group, sel in groups.items():
        keep = w["complete"] & sel
        for block in (14, 7, 28) if group == "all" else (14,):
            panel = v2.Panel(cases, a, roster, block_days=block, extra_mask=keep[:, None])
            loss = {m: panel.losses(q[m])["wis"] for m in models}
            for m1, m2 in pairs:
                r = panel.paired(loss[m1], loss[m2])
                rows.append(
                    dict(
                        lead=lead,
                        group=group,
                        a=m1,
                        b=m2,
                        block_days=block,
                        wis_a=panel.scaled(loss[m1]),
                        wis_b=panel.scaled(loss[m2]),
                        **r,
                        cases=int(keep.sum()),
                        days=int(len(np.unique(panel.day))),
                        slots=int(len(panel.y)),
                        incomplete_weather_cases=int((sel & ~w["complete"]).sum()),
                    )
                )
    return rows


COMMON = dict(
    cases="eligible test cases with a complete issued future path",
    inference="paired, calendar blocks resampled jointly across sites (score.Panel.paired), "
    "3,999 draws; 14-day blocks primary, 7 and 28 days for the overall row",
    seasons={k: list(v) for k, v in SEASONS.items()},
    warm_up="issued target-day mean of the future path >= mean of the past series over the "
    "336 slots up to the issue reading + 3 C (per site-day)",
)


def show(t):
    with pd.option_context("display.width", 240, "display.max_columns", 30):
        print(t.round(3).to_string(index=False))


def score(args):
    t0 = time.monotonic()
    a, roster = load_panel()
    rows = [r for lead in args.lead for r in paired_rows(lead, [(ARM, REF)], a, roster)]
    t = pd.DataFrame(rows)
    DEST.mkdir(parents=True, exist_ok=True)
    t.to_csv(DEST / "paired_temp_vs_flag.csv", index=False)
    meta = dict(
        contrast=f"{ARM} minus {REF}: scaled WIS, percent of the site's pre-test mean import; "
        "negative = temperature helps",
        **COMMON,
        leads_scored=list(args.lead),
        runtime_s=round(time.monotonic() - t0, 1),
        rows=t.to_dict(orient="records"),
    )
    if 2 not in args.lead:
        meta["deviation"] = (
            "Protocol H6 specifies leads 1 and 2. Lead 2 was dropped to save GPU time (GPU shared "
            "by three jobs); only lead 1 was forecast and scored. The lead-2 input file "
            "(inputs/temperature_test_d02.npz) was built but not used."
        )
    with open(DEST / "paired_temp_vs_flag.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)
    show(t.drop(columns=["a", "b"]))


def placebo(args):
    t0 = time.monotonic()
    a, roster = load_panel()
    pairs = [(ARM, PLACEBO), (PLACEBO, REF)]
    t = pd.DataFrame([r for lead in args.lead for r in paired_rows(lead, pairs, a, roster)])
    primary = t[t.a.eq(ARM) & t.b.eq(PLACEBO) & t.group.eq("all") & t.block_days.eq(14)]
    assert len(primary) == len(args.lead)
    DEST.mkdir(parents=True, exist_ok=True)
    t.to_csv(DEST / "paired_tempclim.csv", index=False)
    meta = dict(
        question="Is the temperature gain day-specific weather information, or does any smooth "
        "temperature-shaped covariate help?",
        placebo=f"{PLACEBO}: flag plus the site's climatology of the same past series in place of "
        "every past and future temperature value (weather.py clim)",
        contrasts={
            f"{ARM} - {PLACEBO}": "day-specific information (negative = issued weather helps "
            "beyond climatology)",
            f"{PLACEBO} - {REF}": "generic covariate effect (negative = climatology helps)",
        },
        decision_rule=f"fixed before any placebo forecast existed: day-specific temperature "
        f"information is confirmed if {ARM} - {PLACEBO} (all lead-1 test cases, 14-day blocks, "
        "3,999 draws, score.Panel.paired) has its upper 95% bound below 0",
        decision={
            f"d{int(r.lead):02d}": dict(change=r.change, lo=r.lo, hi=r.hi, confirmed=bool(r.hi < 0))
            for r in primary.itertuples()
        },
        inputs=clim_report(args),
        **COMMON,
        leads_scored=list(args.lead),
        runtime_s=round(time.monotonic() - t0, 1),
        rows=t.to_dict(orient="records"),
    )
    with open(DEST / "paired_tempclim.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)
    show(t)
    print(json.dumps(meta["decision"], indent=2, default=float))


def clim_report(args, case_set="test"):
    """Distance of the placebo inputs from the issued inputs (recomputed from the npz files)."""
    out = {}
    for lead in args.lead:
        cases = case_frame(case_set, lead)
        target = (cases["first"] - cases["last"] - 1).to_numpy()[:, None] + np.arange(48)
        with (
            np.load(OUT / "inputs" / f"temperature_{case_set}_d{lead:02d}.npz") as f,
            np.load(OUT / "inputs" / f"temperature_clim_{case_set}_d{lead:02d}.npz") as g,
        ):
            gap = np.take_along_axis(f["future"] - g["future"], target, axis=1)
            past_gap = np.abs(f["past"] - g["past"]).mean()
        out[f"d{lead:02d}"] = dict(
            issued_minus_clim_target_slot_mae_c=float(np.abs(gap).mean()),
            issued_minus_clim_target_day_mean_sd_c=float(gap.mean(axis=1).std()),
            past_minus_clim_mae_c=float(past_gap),
        )
    return out


def confirm(args):
    """Second-period confirmation on Y2 (inputs/confirm.parquet), lead 1."""
    t0 = time.monotonic()
    a, roster = load_panel()
    pairs = [(ARM, PLACEBO), (ARM, REF), (PLACEBO, REF)]
    t = pd.DataFrame(paired_rows(1, pairs, a, roster, "confirm"))
    primary = t[t.a.eq(ARM) & t.b.eq(PLACEBO) & t.group.eq("all") & t.block_days.eq(14)].iloc[0]
    cases = case_frame("confirm", 1)
    DEST.mkdir(parents=True, exist_ok=True)
    t.to_csv(DEST / "paired_confirm.csv", index=False)
    meta = dict(
        question="Does day-specific issued temperature beat its climatology placebo on a second "
        "period (confirmation year Y2)?",
        placebo=f"{PLACEBO}: the climatology excluding Y2 (leave-own-year-out) in place of every "
        "past and future temperature value",
        decision_rule=f"fixed before any confirmation forecast existed: day-specific weather is "
        f"confirmed if {ARM} - {PLACEBO} (Y2, lead 1, every eligible case, clock-change days not "
        "scored, 14-day blocks, 3,999 draws, score.Panel.paired) has its upper 95% bound below 0",
        decision=dict(
            change=primary.change, lo=primary.lo, hi=primary.hi, confirmed=bool(primary.hi < 0)
        ),
        confirmed=bool(primary.hi < 0),
        inputs=clim_report(args, "confirm"),
        **{
            **COMMON,
            "cases": f"every eligible lead-1 case with a target day {CONFIRM[0]} to {CONFIRM[1]} "
            f"(inputs/confirm.parquet, {len(cases)} cases, {cases.day.nunique()} days; history "
            "as for test: all available up to 32,768 slots from the site's first original "
            "reading) and a complete issued future path; clock-change days not scored; scale "
            "and weights as for test",
        },
        runtime_s=round(time.monotonic() - t0, 1),
        rows=t.to_dict(orient="records"),
    )
    with open(DEST / "paired_confirm.json", "w") as f:
        json.dump(meta, f, indent=2, default=float)
    show(t)
    print(json.dumps(meta["decision"], indent=2, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = dict(
        build=build, score=score, clim=clim, placebo=placebo, trees=trees, confirm=confirm
    )
    commands["confirm-set"] = confirm_set
    p.add_argument("what", choices=list(commands))
    p.add_argument("--set", default="test")
    p.add_argument("--lead", type=int, nargs="+", default=[1])
    args = p.parse_args()
    commands[args.what](args)
