"""Recency-weighted conditional kernel density forecasts on the v2 cases (Arora and Taylor).

In the spirit of Arora and Taylor (2016, Omega 59: conditional kernel density estimation for smart
meter data) and Arora and Taylor (2018, European Journal of Operational Research: special days).
Rules, for target slot s of target day d at site j, issued at the case's last input row ``last``:

* Donors: original readings ``y`` at slot s, and at slots s-1 and s+1 of the same day (within the
  day: slot 0 has no s-1, slot 47 no s+1), on days d' from the issue day back 364 days (the last 52
  weeks), whose readings ended by the issue (row <= last).
* Normalisation: a donor is divided by its own day's issue-time-style level, the mean of ``hist``
  over the 336 slots ending at slot 32 of day d'-1 (floor 0.1 kWh), and rescaled by the case's
  level L, the mean of ``hist`` over the 336 slots ending at ``last`` (floor 0.1; as references).
* Weight: lambda ** (age / 7) with age = d - d' in days, times a day-type kernel (1 when the donor
  day has the target day's type, kappa otherwise; types Mon-Fri, Sat, Sun), times a time kernel
  (1 at slot s, rho at s-1 and s+1). If no donor has a positive weight (kappa = 0 and no donor of
  the target's type), kappa = 1 for that case; if still none, rho = 1 (both counted).
* Density: a Gaussian kernel on log(normalised donor) with bandwidth h (log units); the forecast
  distribution of the reading is L times the exponential of the weighted Gaussian mixture.
* Quantiles at the 13 LEVELS by safeguarded Newton root-finding on the mixture CDF (bracketed,
  monotone across levels; the normal CDF from a 1/512-step table on [-8, 8], linear interpolation).
* Tuning on validation cases (split == validation, eligible, usable), per lead and variant, over
  the full grid lambda x kappa x rho x h below (180 settings); criterion: equal-site mean of site
  mean WIS (7 WIS levels) over original target slots divided by roster.scale_kwh, in percent
  (score.py's primary metric). Ties go to the first setting in grid order. Grid history (all on
  validation): the planned lambda grid (0.80, 0.90, 0.95, 0.98) was extended by 0.60 and 0.70 after
  a pilot put the optimum at 0.80, its edge; a first full run with h in (0.02, 0.03, 0.04, 0.06)
  chose h = 0.06, its edge, at leads 2, 7 and 14, so h 0.09 and 0.13 were added (0.03 dropped);
  rho 0.75 and 1.0 were probed on a validation subsample and were worse than 0.5.
* Variants. ``kde``: bank holidays are ordinary weekdays. ``kde_holiday``: a bank-holiday target
  day and donor bank holidays are typed Sunday (the Arora-Taylor special-day rule; the target's
  flag comes from the advance calendar).
* A (case, slot) without any donor (none in this record so far) takes the weekly persistence value
  at every level; the count is logged.

    CUDA_VISIBLE_DEVICES="" nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/kde.py \
        run --threads 2

Writes forecasts/dXX/{kde,kde_holiday}.npy and kde.json (grid, validation scores, selections,
runtime).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    ISSUE_SLOT,
    LEADS,
    LEVELS,
    OUT,
    WIS_LEVELS,
    load_cases,
    load_panel,
    save_forecast,
)
from references import homologous, level, split, targets  # noqa: E402
from scipy.special import ndtr  # noqa: E402

LAMBDAS = (0.60, 0.70, 0.80, 0.90, 0.95, 0.98)  # 0.60, 0.70 added: 0.80 was the edge
KAPPAS = (0.0, 0.1, 0.3)
RHOS = (0.0, 0.5)
BANDWIDTHS = (0.02, 0.04, 0.06, 0.09, 0.13)
VARIANTS = ("kde", "kde_holiday")
WINDOW_DAYS = 364
MAX_AGE = WINDOW_DAYS + max(LEADS) + 1
STEP = 512  # table points per unit of z
TABLE = ndtr(np.arange(-8 * STEP, 8 * STEP + 2) / STEP)
REFERENCES = (
    "Arora and Taylor (2016), Omega 59 (conditional kernel density, smart meter data); "
    "Arora and Taylor (2018), European Journal of Operational Research (special days)"
)


def prepare(a):
    """Log normalised donors (days, 48, sites) and day types (variants, days)."""
    n, sites = a["y"].shape
    assert n % 48 == 0 and (a["slot"].reshape(-1, 48) == np.arange(48)).all()
    nd = n // 48
    csum = np.vstack([np.zeros((1, sites)), np.cumsum(a["hist"].astype("float64"), axis=0)])
    end = np.arange(nd) * 48 - 48 + ISSUE_SLOT  # slot 32 of day d - 1
    e = np.maximum(end, 335)
    lday = np.maximum((csum[e + 1] - csum[e - 335]) / 336, 0.1)
    lday[end < 335] = np.nan
    y = a["y"].astype("float64").reshape(nd, 48, sites)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.log(y / lday[:, None, :])
    u[~(y > 0)] = np.nan
    weekday = a["weekday"][::48].astype(int)
    holiday = a["holiday"][::48] > 0
    plain = np.select([weekday < 5, weekday == 5], [0, 1], 2)
    types = np.stack([plain, np.where(holiday, 2, plain)]).astype(np.int8)
    return np.ascontiguousarray(u), types


@numba.njit
def _mix_eval(x, u, w, cumw, m, h, tab):
    """Unnormalised mixture CDF at x and its derivative (donors sorted by u)."""
    lo = np.searchsorted(u[:m], x - 8.0 * h)
    hi = np.searchsorted(u[:m], x + 8.0 * h)
    small = 0.0
    inv = 1.0 / h
    top = tab.shape[0] - 2
    big = cumw[lo]
    for i in range(lo, hi):
        wi = w[i]
        if wi == 0.0:
            continue
        p = ((x - u[i]) * inv + 8.0) * 512.0
        k = int(p)
        if k >= top:
            big += wi
            continue
        if k < 0:
            continue
        t0 = tab[k]
        dt = tab[k + 1] - t0
        big += wi * (t0 + (p - k) * dt)
        small += wi * dt
    return big, small * 512.0 * inv


@numba.njit
def _quantiles(u, w, cumw, m, h, taus, tab, out):
    """Quantiles (log scale) of the weighted Gaussian mixture, monotone in tau."""
    total = cumw[m]
    floor = u[0] - 8.0 * h
    ceil = u[m - 1] + 8.0 * h
    for t in range(taus.shape[0]):
        goal = taus[t] * total
        k = np.searchsorted(cumw[: m + 1], goal) - 1
        k = min(max(k, 0), m - 1)
        lo, hi = floor, ceil
        x = u[k]
        if x <= lo or x >= hi:
            x = 0.5 * (lo + hi)
        for _ in range(100):
            f, df = _mix_eval(x, u, w, cumw, m, h, tab)
            g = f - goal
            if g < 0:
                lo = x
            else:
                hi = x
            xn = x - g / df if df > 0 else 0.5 * (lo + hi)
            if xn <= lo or xn >= hi:
                xn = 0.5 * (lo + hi)
            if abs(xn - x) < 1e-6 * h or hi - lo < 1e-6 * h:
                x = xn
                break
            x = xn
        out[t] = x
        floor = x


@numba.njit(parallel=True)
def kernel(
    U,
    types,
    day,
    last,
    site,
    L,
    yt,
    decay,
    kap,
    rho,
    bw,
    taus,
    tab,
    tuning,
    qout,
    score,
    count,
    flags,
):
    """Conditional kernel density forecasts of every case and slot, for every variant/setting.

    tuning: score[c, v, s] += WIS of each scored slot (y finite), count[c] scored slots.
    else: qout[c, v, s, slot, :] quantiles at taus (all 48 slots).
    flags[c, 0] slots without donors, [c, 1] kappa fallbacks, [c, 2] rho fallbacks.
    """
    n = day.shape[0]
    V = types.shape[0]
    S = kap.shape[1]
    T = taus.shape[0]
    cap = 3 * (WINDOW_DAYS + 1)
    for c in numba.prange(n):
        us = np.empty(cap)
        ag = np.empty(cap, np.int64)
        nb = np.empty(cap, np.bool_)
        ty = np.empty((V, cap), np.int8)
        su = np.empty(cap)
        sag = np.empty(cap, np.int64)
        snb = np.empty(cap, np.bool_)
        sty = np.empty((V, cap), np.int8)
        sw = np.empty(cap)
        cw = np.empty(cap + 1)
        x = np.empty(T)
        issue = last[c] // 48
        d = day[c]
        j = site[c]
        for s in range(48):
            y = yt[c, s]
            if tuning and not np.isfinite(y):
                continue
            m = 0
            for dd in range(issue, max(issue - WINDOW_DAYS - 1, -1), -1):
                for sp in range(s - 1, s + 2):
                    if sp < 0 or sp > 47 or dd * 48 + sp > last[c]:
                        continue
                    v = U[dd, sp, j]
                    if np.isnan(v):
                        continue
                    us[m] = v
                    ag[m] = d - dd
                    nb[m] = sp != s
                    for vv in range(V):
                        ty[vv, m] = types[vv, dd]
                    m += 1
            if m == 0:
                flags[c, 0] += 1
                continue
            order = np.argsort(us[:m])
            for k in range(m):
                o = order[k]
                su[k] = us[o]
                sag[k] = ag[o]
                snb[k] = nb[o]
                for vv in range(V):
                    sty[vv, k] = ty[vv, o]
            for vv in range(V):
                tt = types[vv, d]
                for si in range(S):
                    kp = kap[vv, si]
                    rh = rho[vv, si]
                    acc = 0.0
                    for attempt in range(3):
                        acc = 0.0
                        cw[0] = 0.0
                        for k in range(m):
                            wk = decay[vv, si, sag[k]]
                            if sty[vv, k] != tt:
                                wk *= kp
                            if snb[k]:
                                wk *= rh
                            sw[k] = wk
                            acc += wk
                            cw[k + 1] = acc
                        if acc > 0:
                            break
                        if attempt == 0:
                            kp = 1.0
                            flags[c, 1] += 1
                        else:
                            rh = 1.0
                            flags[c, 2] += 1
                    _quantiles(su, sw, cw, m, bw[vv, si], taus, tab, x)
                    if tuning:
                        tot = 0.0
                        for t in range(T):
                            dl = y - L[c] * np.exp(x[t])
                            tot += max(taus[t] * dl, (taus[t] - 1.0) * dl)
                        score[c, vv, si] += 2.0 * tot / T
                    else:
                        for t in range(T):
                            qout[c, vv, si, s, t] = L[c] * np.exp(x[t])
            count[c] += 1


def settings_arrays(grid):
    """Per-variant settings (V, S) and decay tables (V, S, MAX_AGE) from lists of dicts."""
    V, S = len(grid), len(grid[0])
    ages = np.arange(MAX_AGE)
    decay = np.empty((V, S, MAX_AGE))
    kap, rho, bw = (np.empty((V, S)) for _ in range(3))
    for v in range(V):
        for s, g in enumerate(grid[v]):
            decay[v, s] = g["lambda"] ** (ages / 7.0)
            kap[v, s], rho[v, s], bw[v, s] = g["kappa"], g["rho"], g["h"]
    return decay, kap, rho, bw


def inputs(c, a):
    day = (c["first"].to_numpy() // 48).astype(np.int64)
    return (
        day,
        c["last"].to_numpy().astype(np.int64),
        c.j.to_numpy().astype(np.int64),
        level(c, a).astype("float64"),
    )


def tune(c, a, U, types, grid, roster):
    day, last, site, L = inputs(c, a)
    yt = a["y"][targets(c), site[:, None]].astype("float64")
    decay, kap, rho, bw = settings_arrays([grid] * len(VARIANTS))
    V, S = kap.shape
    score = np.zeros((len(c), V, S))
    count = np.zeros(len(c), np.int64)
    flags = np.zeros((len(c), 3), np.int64)
    dummy = np.zeros((1, 1, 1, 1, 1))
    kernel(
        U,
        types,
        day,
        last,
        site,
        L,
        yt,
        decay,
        kap,
        rho,
        bw,
        WIS_LEVELS.astype("float64"),
        TABLE,
        True,
        dummy,
        score,
        count,
        flags,
    )
    scale = roster.set_index("j").scale_kwh
    per_site = pd.DataFrame(score.reshape(len(c), -1)).groupby(site).sum()
    n = pd.Series(count).groupby(site).sum()
    keep = n[n > 0].index
    scaled = per_site.loc[keep].div(n[keep], axis=0).div(scale.reindex(keep), axis=0)
    wis = 100 * scaled.mean(axis=0).to_numpy().reshape(V, S)
    return wis, flags.sum(axis=0), int(count.sum()), len(keep)


def forecast(c, a, U, types, chosen):
    day, last, site, L = inputs(c, a)
    decay, kap, rho, bw = settings_arrays([[g] for g in chosen])
    V = len(chosen)
    q = np.full((len(c), V, 1, 48, len(LEVELS)), np.nan)
    flags = np.zeros((len(c), 3), np.int64)
    kernel(
        U,
        types,
        day,
        last,
        site,
        L,
        np.zeros((len(c), 48)),
        decay,
        kap,
        rho,
        bw,
        LEVELS.astype("float64"),
        TABLE,
        False,
        q,
        np.zeros((1, 1, 1)),
        np.zeros(len(c), np.int64),
        flags,
    )
    q = q[:, :, 0]
    gap = np.isnan(q).any(axis=-1)
    persistence = a["hist"][homologous(c, 0), site[:, None]]
    for v in range(V):
        q[:, v][gap[:, v]] = persistence[gap[:, v]][:, None]
    return q, flags.sum(axis=0), int(gap.sum())


def run(leads, threads, quick):
    numba.set_num_threads(threads)
    a, roster = load_panel()
    U, types = prepare(a)
    grid = [
        dict(zip(("lambda", "kappa", "rho", "h"), g, strict=False))
        for g in itertools.product(LAMBDAS, KAPPAS, RHOS, BANDWIDTHS)
    ]
    path = OUT / "kde.json"
    rules = dict(
        references=REFERENCES,
        window_days=WINDOW_DAYS,
        neighbour_slots="s-1, s+1 within the day",
        donor_level="mean hist over the 336 slots ending at slot 32 of the donor day - 1 (floor 0.1)",
        case_level="mean hist over the 336 slots ending at the issue (floor 0.1)",
        day_types="Mon-Fri, Sat, Sun; kde_holiday types bank holidays (target and donors) as Sun",
        kernel="Gaussian on log(normalised donor), bandwidth h",
        weights="lambda^(age days / 7) x (1 same type | kappa) x (1 slot s | rho neighbours)",
        grid=dict(lambda_=LAMBDAS, kappa=KAPPAS, rho=RHOS, h=BANDWIDTHS),
        criterion="validation equal-site mean of site mean WIS / scale_kwh (%)",
        grid_note="lambda 0.60 and 0.70 added to the planned grid after a validation pilot put "
        "the optimum at its edge (0.80); h 0.09 and 0.13 added (0.03 dropped) after a first full "
        "run chose h = 0.06, its edge, at leads 2, 7 and 14; rho 0.75 and 1.0 probed on a "
        "validation subsample and worse than 0.5",
    )
    for lead in leads:
        c = load_cases(lead)
        val, test = split(c, "validation"), split(c, "test")
        if quick:
            val = val[val.day.dt.dayofweek.isin([0, 5]) | val.holiday].reset_index(drop=True)
        t0 = time.time()
        wis, tflags, slots, sites = tune(val, a, U, types, grid, roster)
        t_tune = time.time() - t0
        chosen = [grid[int(np.argmin(wis[v]))] for v in range(len(VARIANTS))]
        entry = dict(
            threads=threads,
            validation_cases=len(val),
            validation_slots=slots,
            validation_sites=sites,
            tuning_flags=dict(
                zip(("no_donor", "kappa_fallback", "rho_fallback"), map(int, tflags), strict=False)
            ),
            tune_seconds=t_tune,
        )
        for v, name in enumerate(VARIANTS):
            entry[name] = dict(
                selected=chosen[v],
                validation_wis=float(wis[v].min()),
                grid_validation_wis=[
                    dict(**g, wis=float(w)) for g, w in zip(grid, wis[v], strict=False)
                ],
            )
        print(
            lead,
            "tuned",
            f"{t_tune:.0f} s",
            [(n, entry[n]["selected"], round(entry[n]["validation_wis"], 3)) for n in VARIANTS],
            flush=True,
        )
        if quick:
            continue
        t0 = time.time()
        q, fflags, gaps = forecast(test, a, U, types, chosen)
        entry["forecast_seconds"] = time.time() - t0
        entry["test_cases"] = len(test)
        entry["forecast_flags"] = dict(
            zip(("no_donor", "kappa_fallback", "rho_fallback"), map(int, fflags), strict=False)
        )
        entry["persistence_filled_slots"] = gaps
        for v, name in enumerate(VARIANTS):
            save_forecast(name, lead, q[:, v])
        log = json.loads(path.read_text()) if path.exists() else {}  # merge: leads run apart
        log["rules"] = rules
        log[f"d{lead:02d}"] = entry
        path.write_text(json.dumps(log, indent=2))
        print(
            lead,
            "forecast",
            f"{entry['forecast_seconds']:.0f} s",
            entry["forecast_flags"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["run"])
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="timing probe on a validation subset")
    args = parser.parse_args()
    run(args.leads, args.threads, args.quick)
