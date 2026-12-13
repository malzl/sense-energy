"""LEAR on the v2 cases: one LASSO-estimated autoregression per half-hour, re-estimated at every issue.

Port of code/scripts/hospital_forecast/lear.py (archive) to the v2 wall-clock panel. LEAR follows
Lago, Marcjasz, De Schutter and Weron (2021, Applied Energy 293, 116983) and its epftoolbox
implementation, adapted to a 16:30 issue. Rules (unchanged from the archive unless stated):

* Days. A local day is a block of 48 consecutive panel rows (row = 48 * day + slot); no folding of
  repeated autumn slots and no spring interpolation (the v2 panel already holds 48 wall-clock slots
  per day). Clock-change days stay in the calibration data as they stand in the panel.
* Inputs (185): the 33 readings of the issue day up to the slot labelled 16:00, the 48 readings of
  each of the two days before the issue day, the 48 readings of the most recent complete day with
  the target's weekday (target - 7 days at leads 1 and 2, target - 14 at lead 7, target - 21 at
  lead 14), seven weekday dummies and the bank-holiday flag of the target day. Inputs come from the
  causally filled history ``hist``; targets are original readings ``y`` only.
* Calibration days. A target day is usable when its own issue (at this lead) met the v2 eligibility
  rule (at least 269 of the 336 slots ending at slot 32 of its issue day original, and at least one
  of the last 48) and it holds at least one original reading. For a forecast issued on day i, only
  usable days up to i - 1 (readings ended before the issue) enter.
* Windows. Each site, lead, issue and half-hour has its own model, estimated on the latest 56, 84
  and 364 usable days and on all usable days so far; a half-hour model needs 28 target readings.
* Estimation. Continuous inputs and the target are scaled on the window by median and MAD/0.6745,
  then asinh; dummies stay 0/1. lambda minimises the AIC on the LARS-lasso path with the noise
  variance set to the variance of the scaled target, as ``LassoLarsIC(criterion="aic",
  noise_variance=var)``. A compiled LARS-lasso follows scikit-learn's solver step by step and stops
  once no later knot can have a lower AIC; every 41st fit is repeated with LassoLarsIC at three
  half-hours and the differences logged.
* Forecast. Each window's back-transformed forecast is kept between 0 and the window's highest
  original reading of that half-hour (the asinh back-transform is exponential); the LEAR point is
  the mean over the windows that have a forecast. A half-hour with no window forecast (fewer than
  28 readings in every window) takes the weekly persistence value (latest same-weekday slot of
  ``hist`` ended by the issue); the count is logged (new in v2; the archive raised an error).
* Quantiles: ``references.intervals`` (validation residual quantiles by clock band, in units of the
  issue-time weekly level) from LEAR's own forecasts for the validation cases.

    CUDA_VISIBLE_DEVICES="" nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/lear_v2.py \
        fit --workers 8 --leads 1 7
    .venv/bin/python code/scripts/hospital_forecast_v2/lear_v2.py write --leads 1 7

Per-site fits are cached outside the repository (``--cache``, resumable); ``write`` saves
forecasts/dXX/lear.npy and the fit log lear_dXX.json.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    CLOCK_CHANGES,
    ISSUE_SLOT,
    LEADS,
    OUT,
    load_cases,
    load_panel,
    save_forecast,
)
from references import homologous, intervals, split, targets  # noqa: E402
from sklearn.linear_model import LassoLarsIC  # noqa: E402

WINDOWS = (56, 84, 364, 0)  # days; 0 means every usable day so far
N_CONT = ISSUE_SLOT + 1 + 3 * 48  # 177 lagged readings
N_INPUTS = N_CONT + 7 + 1
BLOCKS = {
    "Issue day to 16:30": (0, ISSUE_SLOT + 1),
    "Day before the issue": (ISSUE_SLOT + 1, ISSUE_SLOT + 49),
    "Two days before the issue": (ISSUE_SLOT + 49, ISSUE_SLOT + 97),
    "Same weekday, latest complete": (ISSUE_SLOT + 97, N_CONT),
    "Weekday and bank holiday": (N_CONT, N_INPUTS),
}
MIN_ROWS = 28
MARGIN = 5
EPS = np.finfo(float).eps
CHECK_EVERY = 41
REFERENCE = "Lago, Marcjasz, De Schutter and Weron (2021), Applied Energy 293, 116983"
CACHE = Path("/tmp/claude-1018/s/666138716090/scratchpad/lear_v2_fits")


def day_matrices(a):
    """Panel arrays by local day: every day is 48 consecutive rows starting at slot 0."""
    n, sites = a["y"].shape
    assert n % 48 == 0 and a["slot"][0] == 0 and (a["slot"].reshape(-1, 48) == np.arange(48)).all()
    nd = n // 48
    hist = a["hist"].astype("float64").reshape(nd, 48, sites)
    y = a["y"].astype("float64").reshape(nd, 48, sites)
    weekday = a["weekday"][::48].astype(np.int64)
    holiday = a["holiday"][::48].astype("float64")
    cut = np.arange(nd) * 48 + ISSUE_SLOT  # last input row of an issue on each day
    counts = np.vstack(
        [np.zeros((1, sites), np.int32), np.cumsum(np.isfinite(a["y"]), 0, np.int32)]
    )
    c = np.maximum(cut, 335)
    eligible = (
        (cut[:, None] >= 335)
        & (counts[c + 1] - counts[c - 335] >= 269)
        & (counts[c + 1] - counts[c - 47] > 0)
    )
    return dict(
        hist=hist,
        y=y,
        weekday=weekday,
        holiday=holiday,
        eligible=eligible,
        cut=cut,
        day0=pd.Timestamp(a["day"][0]),
        days=nd,
    )


def design(m, site, target, lead):
    """LEAR inputs of target days at one site; every reading ended by 16:30 on the issue day."""
    target = np.asarray(target)
    issue = target - lead
    week = target - 7 * (lead // 7 + 1)
    h = m["hist"][:, :, site]
    return np.concatenate(
        [
            h[issue, : ISSUE_SLOT + 1],
            h[issue - 1],
            h[issue - 2],
            h[week],
            np.eye(7)[m["weekday"][target]],
            m["holiday"][target, None],
        ],
        axis=1,
    )


def examples(m, site, lead):
    """Usable calibration days of one site and lead, in date order."""
    target = np.arange(7 * (lead // 7 + 1), m["days"])
    keep = m["eligible"][target - lead, site] & np.isfinite(m["y"][target, :, site]).any(axis=1)
    target = target[keep]
    return target, design(m, site, target, lead), m["y"][target, :, site]


def robust(x):
    """Median and MAD/0.6745 of each column, with the standard deviation when the MAD is zero."""
    med = np.median(x, axis=0)
    scale = np.median(np.abs(x - med), axis=0) / 0.6745
    return med, np.where(scale > 1e-9, scale, x.std(axis=0))


@numba.njit
def _cholesky_row(gram, active, k, c, chol):
    v = 0.0
    for i in range(k):
        t = gram[active[i], c]
        for q in range(i):
            t -= chol[i, q] * chol[k, q]
        chol[k, i] = t / chol[i, i]
        v += chol[k, i] * chol[k, i]
    return v


@numba.njit
def _solve(chol, k, rhs):
    u = np.empty(k)
    for i in range(k):
        t = rhs[i]
        for q in range(i):
            t -= chol[i, q] * u[q]
        u[i] = t / chol[i, i]
    x = np.empty(k)
    for i in range(k - 1, -1, -1):
        t = u[i]
        for q in range(i + 1, k):
            t -= chol[q, i] * x[q]
        x[i] = t / chol[i, i]
    return x


@numba.njit
def aic_path(gram, xy, yy, n, sigma2, floor, margin):
    """Coefficients at the minimum-AIC knot of the LARS-lasso path (as the archive's solver).

    Mirrors scikit-learn's ``_lars_path_solver`` (method="lasso"); AIC = RSS / sigma2 + 2 df.
    Stops when the least-squares bound ``floor`` plus twice the inputs (less ``margin``) reaches
    the best AIC so far. Returns (coefficients, 1 if the path ran to its end else 0, knots).
    """
    p = gram.shape[0]
    eps = 2.220446049250313e-16
    tiny = 1.1754943508222875e-38
    coef = np.zeros(p)
    cov = xy.copy()
    active = np.empty(p, np.int64)
    sign = np.zeros(p)
    is_active = np.zeros(p, np.bool_)
    chol = np.zeros((p, p))
    direction = np.zeros(p)
    best = np.zeros(p)
    best_crit = yy / sigma2
    k = 0
    drop = False
    knots = 0
    ended = 1
    while True:
        big = 0.0
        pick = -1
        for j in range(p):
            if not is_active[j] and abs(cov[j]) > big:
                big = abs(cov[j])
                pick = j
        if big / n <= eps or knots >= 2500 or k >= p:
            break
        if not drop:
            v = _cholesky_row(gram, active, k, pick, chol)
            diag = max(np.sqrt(abs(gram[pick, pick] - v)), eps)
            if diag < 1e-7:
                cov[pick] = 0.0
                continue
            chol[k, k] = diag
            active[k] = pick
            sign[k] = 1.0 if cov[pick] > 0 else -1.0
            is_active[pick] = True
            k += 1
        ls = _solve(chol, k, sign[:k])
        total = 0.0
        for i in range(k):
            total += ls[i] * sign[i]
        aa = 1.0 / np.sqrt(total) if total > 0 else np.inf
        if not np.isfinite(aa):
            ridge = chol[:k, :k].copy()
            i = 0
            while not np.isfinite(aa):
                for q in range(k):
                    ridge[q, q] += (2.0**i) * eps
                ls = _solve(ridge, k, sign[:k])
                total = 0.0
                for q in range(k):
                    total += ls[q] * sign[q]
                aa = 1.0 / np.sqrt(max(total, eps))
                i += 1
        for i in range(k):
            ls[i] *= aa
        gamma = big / aa
        for j in range(p):
            if is_active[j]:
                continue
            a = 0.0
            for i in range(k):
                a += gram[j, active[i]] * ls[i]
            direction[j] = a
            g1 = (big - cov[j]) / (aa - a + tiny)
            if 0.0 < g1 < gamma:
                gamma = g1
            g2 = (big + cov[j]) / (aa + a + tiny)
            if 0.0 < g2 < gamma:
                gamma = g2
        drop = False
        leave = -1
        z_min = np.inf
        for i in range(k):
            z = -coef[active[i]] / (ls[i] + tiny)
            if 0.0 < z < z_min:
                z_min = z
                leave = i
        if z_min < gamma:
            gamma = z_min
            drop = True
        knots += 1
        for i in range(k):
            coef[active[i]] += gamma * ls[i]
        for j in range(p):
            if not is_active[j]:
                cov[j] -= gamma * direction[j]
        if drop:
            gone = active[leave]
            coef[gone] = 0.0
            is_active[gone] = False
            for i in range(leave, k - 1):
                active[i] = active[i + 1]
                sign[i] = sign[i + 1]
            k -= 1
            for i in range(k):
                v = _cholesky_row(gram, active, i, active[i], chol)
                chol[i, i] = max(np.sqrt(abs(gram[active[i], active[i]] - v)), eps)
            t = xy[gone]
            for j in range(p):
                t -= gram[gone, j] * coef[j]
            cov[gone] = t
        rss = yy
        df = 0
        for i in range(k):
            ci = coef[active[i]]
            if abs(ci) > eps:
                df += 1
            rss -= 2.0 * ci * xy[active[i]]
            for q in range(k):
                rss += ci * gram[active[i], active[q]] * coef[active[q]]
        crit = rss / sigma2 + 2.0 * df
        if crit < best_crit:
            best_crit = crit
            best[:] = coef
        if floor + 2.0 * (df - margin) >= best_crit:
            ended = 0
            break
    return best, ended, knots


def fit_window(x, y, x0, check_slots=()):
    """Forecast the 48 half-hours of one day from one calibration window (raw, unbounded)."""
    med, scale = robust(x[:, :N_CONT])
    keep = np.flatnonzero(scale > 1e-9)
    dummies = x[:, N_CONT:]
    keep_d = np.flatnonzero(dummies.std(axis=0) > 0)
    z = np.concatenate([np.arcsinh((x[:, keep] - med[keep]) / scale[keep]), dummies[:, keep_d]], 1)
    z0 = np.concatenate([np.arcsinh((x0[keep] - med[keep]) / scale[keep]), x0[N_CONT + keep_d]])
    cols = np.concatenate([keep, N_CONT + keep_d])
    pred = np.full(48, np.nan)
    chosen = np.zeros((48, N_INPUTS), bool)
    status = np.full(48, 2, np.int8)  # 0 stopped early, 1 path ended, 2 too few readings
    checks = []
    shared = None
    for h in range(48):
        ok = np.isfinite(y[:, h])
        if ok.sum() < MIN_ROWS:
            continue
        ym, ys = robust(y[ok, h : h + 1])
        ys = ys[0] if ys[0] > 1e-9 else 1.0
        zy = np.arcsinh((y[ok, h] - ym[0]) / ys)
        if ok.all():
            if shared is None:
                centred = z - z.mean(axis=0)
                shared = (
                    z.mean(axis=0),
                    centred,
                    centred.T @ centred,
                    np.linalg.svd(centred, full_matrices=False)[0],
                )
            mean, zc, gram, span = shared
        else:
            mean = z[ok].mean(axis=0)
            zc = z[ok] - mean
            gram = zc.T @ zc
            span = None
        yc = zy - zy.mean()
        sigma2 = max(float(np.var(zy)), 1e-12)
        xy, yy = zc.T @ yc, float(yc @ yc)
        floor = 0.0 if span is None else max(yy - float(np.sum((span.T @ yc) ** 2)), 0.0) / sigma2
        beta, status[h], _ = aic_path(gram, xy, yy, len(zy), sigma2, floor, MARGIN)
        zhat = zy.mean() + (z0 - mean) @ beta
        with np.errstate(over="ignore"):  # an overflow is bounded later (window maximum)
            pred[h] = ym[0] + ys * np.sinh(zhat)
        chosen[h, cols] = np.abs(beta) > EPS
        if h in check_slots:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = LassoLarsIC(
                    criterion="aic", noise_variance=sigma2, max_iter=2500, precompute=False
                )
                ref.fit(z[ok], zy)
            checks.append(
                (
                    float(abs(ref.predict(z0[None])[0] - zhat)),
                    int(np.count_nonzero(ref.coef_)),
                    int(chosen[h].sum()),
                )
            )
    return pred, chosen, status, checks


_M = {}


def site_task(task):
    lead, site, origins, path = task
    start = time.time()
    m = _M["m"]
    days, x, y = examples(m, site, lead)
    x0 = design(m, site, origins, lead)
    shape = (len(origins), len(WINDOWS), 48)
    raw = np.full(shape, np.nan)
    top = np.full(shape, np.nan)
    df = np.zeros(shape, np.int16)
    status = np.full(shape, 2, np.int8)
    rows = np.zeros((len(origins), len(WINDOWS)), np.int32)
    chosen = np.zeros((len(WINDOWS), 48, N_INPUTS), np.int32)
    checks = []
    fit = 0
    for i, target in enumerate(origins):
        end = np.searchsorted(days, target - lead - 1, side="right")
        for w, window in enumerate(WINDOWS):
            begin = 0 if window == 0 else max(0, end - window)
            rows[i, w] = end - begin
            if end - begin < MIN_ROWS:
                continue
            fit += 1
            slots = (0, 20, 36) if fit % CHECK_EVERY == 0 else ()
            p, c, s, ch = fit_window(x[begin:end], y[begin:end], x0[i], slots)
            raw[i, w], status[i, w], df[i, w] = p, s, c.sum(axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                top[i, w] = np.nanmax(y[begin:end], axis=0)
            chosen[w] += c
            checks += [(w, *item) for item in ch]
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        origins=origins,
        raw=raw,
        top=top,
        df=df,
        status=status,
        rows=rows,
        chosen=chosen,
        checks=np.array(checks, dtype=float).reshape(-1, 4),
        seconds=time.time() - start,
    )
    tmp.replace(path)
    return lead, site, len(origins), time.time() - start


def case_sets(lead):
    c = load_cases(lead)
    return split(c, "validation"), split(c, "test")


def fit(workers, leads, sites, cache, limit):
    a, _ = load_panel()
    m = day_matrices(a)
    _M["m"] = m
    # Compile the solver once before forking.
    g = np.eye(3)
    aic_path(g, np.ones(3), 3.0, 3, 1.0, 0.0, MARGIN)
    tasks = []
    for lead in leads:
        val, test = case_sets(lead)
        origins = pd.concat([val, test])
        target = np.asarray((origins.day - m["day0"]).dt.days)
        np.testing.assert_array_equal(m["cut"][target - lead], origins["last"].to_numpy())
        np.testing.assert_array_equal(target * 48, origins["first"].to_numpy())
        assert m["eligible"][target - lead, origins.j.to_numpy()].all()
        origins = origins.assign(target=target)
        (cache / f"d{lead:02d}").mkdir(parents=True, exist_ok=True)
        for site, group in origins.groupby("j"):
            if sites and site not in sites:
                continue
            path = cache / f"d{lead:02d}" / f"site{site:03d}.npz"
            org = np.unique(group.target.to_numpy())
            if limit:
                org = org[:: max(1, len(org) // limit)][:limit]
                path = cache / f"d{lead:02d}" / f"probe_site{site:03d}.npz"
            if not path.exists():
                tasks.append((lead, int(site), org, path))
    tasks.sort(key=lambda t: -len(t[2]) * (1 + t[0] / 14))
    print(f"{len(tasks)} site-lead tasks", flush=True)
    start = time.time()
    context = multiprocessing.get_context("fork")
    with context.Pool(workers) as pool:
        for done, (lead, site, n, seconds) in enumerate(pool.imap_unordered(site_task, tasks), 1):
            print(
                f"{done}/{len(tasks)} lead {lead} site {site}: {n} origins, {seconds:.0f} s "
                f"({(time.time() - start) / 60:.1f} min)",
                flush=True,
            )
    wall = time.time() - start
    print(f"fit wall {wall / 60:.1f} min", flush=True)
    if not limit and tasks:
        with open(cache / "wall.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "leads": list(leads),
                        "workers": workers,
                        "tasks": len(tasks),
                        "wall_seconds": wall,
                    }
                )
                + "\n"
            )


def gather(part, lead, m, cache):
    """Bounded window forecasts (cases, windows, 48) on one case set, and fit diagnostics."""
    target = np.asarray((part.day - m["day0"]).dt.days)
    out = np.full((len(part), len(WINDOWS), 48), np.nan)
    clipped = 0
    for site in np.unique(part.j):
        with np.load(cache / f"d{lead:02d}" / f"site{site:03d}.npz") as f:
            rows = np.flatnonzero(part.j.to_numpy() == site)
            pos = pd.Index(f["origins"]).get_indexer(target[rows])
            assert (pos >= 0).all()
            raw, top = f["raw"][pos], f["top"][pos]
        bounded = np.clip(raw, 0, np.where(np.isnan(top), np.inf, top))
        clipped += int((~np.isnan(raw) & (bounded != raw)).sum())  # includes sinh overflows
        out[rows] = bounded
    return out, clipped


def site_nmae_masked(p, c, a):
    """Site-scaled MAE (% of site mean observed) on original, non-clock-change target slots."""
    y = a["y"][targets(c), c.j.to_numpy()[:, None]]
    ok = np.isfinite(y) & ~c.day.isin(CLOCK_CHANGES).to_numpy()[:, None]
    e = pd.Series(np.where(ok, np.abs(p - y), 0).sum(1)).groupby(c.j.to_numpy()).sum()
    d = pd.Series(np.where(ok, y, 0).sum(1)).groupby(c.j.to_numpy()).sum()
    return float((e / d.replace(0, np.nan)).mean() * 100)


def write(leads, cache):
    a, _ = load_panel()
    m = day_matrices(a)
    walls = []
    if (cache / "wall.jsonl").exists():
        walls = [json.loads(line) for line in (cache / "wall.jsonl").read_text().splitlines()]
    for lead in leads:
        val, test = case_sets(lead)
        (vw, vclip), (tw, tclip) = gather(val, lead, m, cache), gather(test, lead, m, cache)
        points = {}
        fallback = {}
        for name, part, w in (("validation", val, vw), ("test", test, tw)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p = np.nanmean(w, axis=1)
            gap = np.isnan(p)
            fallback[name] = int(gap.sum())
            persistence = a["hist"][homologous(part, 0), part.j.to_numpy()[:, None]]
            points[name] = np.where(gap, persistence, np.maximum(p, 0))
        q = intervals(val, test, a, points["validation"], points["test"])
        save_forecast("lear", lead, q)
        windows = {}
        for k, window in enumerate(WINDOWS):
            label = f"window_{window or 'all'}"
            windows[label] = {
                name: site_nmae_masked(np.where(np.isnan(w[:, k]), points[name], w[:, k]), part, a)
                for name, part, w in (("validation", val, vw), ("test", test, tw))
            }
            windows[label]["missing_pct_test"] = float(100 * np.isnan(tw[:, k]).mean())
        stats = {}
        for site in np.unique(np.r_[val.j, test.j]):
            with np.load(cache / f"d{lead:02d}" / f"site{site:03d}.npz") as f:
                for key in ("df", "status", "rows", "checks", "seconds", "chosen"):
                    stats.setdefault(key, []).append(f[key])
        df, status = np.concatenate(stats["df"]), np.concatenate(stats["status"])
        rows, checks = np.concatenate(stats["rows"]), np.concatenate(stats["checks"])
        chosen = np.sum(stats["chosen"], axis=0)
        per_window = []
        for k, window in enumerate(WINDOWS):
            fitted = status[:, k] < 2
            mine = checks[checks[:, 0] == k]
            share = chosen[k].sum(axis=0) / max(fitted.sum(), 1)
            per_window.append(
                dict(
                    window=window or "all",
                    mean_days=float(rows[:, k].mean()),
                    min_days=int(rows[:, k].min()),
                    fitted_halfhours_pct=float(100 * fitted.mean()),
                    mean_inputs=float(df[:, k][fitted].mean()),
                    median_inputs=float(np.median(df[:, k][fitted])),
                    path_ended_pct=float(100 * (status[:, k] == 1)[fitted].mean()),
                    input_share_by_block={
                        b: float(share[lo:hi].sum() / max(share.sum(), 1e-12))
                        for b, (lo, hi) in BLOCKS.items()
                    },
                    sklearn_checks=len(mine),
                    sklearn_max_abs_diff_scaled=float(mine[:, 1].max()) if len(mine) else None,
                    sklearn_same_input_count_pct=float(100 * np.mean(mine[:, 2] == mine[:, 3]))
                    if len(mine)
                    else None,
                )
            )
        log = dict(
            model="lear",
            lead=lead,
            reference=REFERENCE,
            rules=dict(
                windows_days=[w or "all" for w in WINDOWS],
                inputs=N_INPUTS,
                blocks={b: list(e) for b, e in BLOCKS.items()},
                issue_slot=ISSUE_SLOT,
                min_target_readings=MIN_ROWS,
                stop_margin_inputs=MARGIN,
                eligibility="issue day: >= 269 of 336 slots and >= 1 of 48 original",
                quantiles="references.intervals from LEAR validation forecasts",
            ),
            validation_cases=len(val),
            test_cases=len(test),
            validation_site_nmae=site_nmae_masked(points["validation"], val, a),
            test_site_nmae=site_nmae_masked(points["test"], test, a),
            windows=windows,
            fits=per_window,
            clipped_window_forecasts=dict(validation=vclip, test=tclip),
            persistence_fallback_halfhours=fallback,
            cpu_seconds=float(np.sum(stats["seconds"])),
            fit_runs=[w for w in walls if lead in w["leads"]],
        )
        (OUT / f"lear_d{lead:02d}.json").write_text(json.dumps(log, indent=2))
        print(
            lead,
            json.dumps(
                {
                    k: log[k]
                    for k in (
                        "validation_site_nmae",
                        "test_site_nmae",
                        "persistence_fallback_halfhours",
                        "cpu_seconds",
                    )
                }
            ),
            flush=True,
        )


def probe(cache):
    """Runtime of the probe fits (``fit --limit``)."""
    for path in sorted(cache.glob("d*/probe_site*.npz")):
        with np.load(path) as f:
            print(
                path.parent.name,
                path.name,
                len(f["origins"]),
                float(f["seconds"]),
                float(f["seconds"]) / len(f["origins"]),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fit", "write", "probe"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    parser.add_argument("--sites", type=int, nargs="+", default=[])
    parser.add_argument("--limit", type=int, default=0, help="origins per site (runtime probe)")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    if args.step == "fit":
        fit(args.workers, args.leads, set(args.sites), args.cache, args.limit)
    elif args.step == "write":
        write(args.leads, args.cache)
    else:
        probe(args.cache)
