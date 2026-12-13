"""LEAR benchmark at five leads: one LASSO-estimated autoregression for each half-hour of the day.

LEAR follows Lago, Marcjasz, De Schutter and Weron (2021, Applied Energy 293, 116983) and its
epftoolbox implementation, adapted to the information available at a 16:30 issue:

* Inputs (185): the 33 readings of the issue day up to 16:30, the 48 readings of each of the two
  days before it, the 48 readings of the most recent complete day with the target's weekday, seven
  weekday dummies and a bank-holiday indicator of the target day. One day ahead these are LEAR's
  lags d-1 (to 16:30), d-2, d-3 and d-7. Readings come from the benchmark's input history
  (``hist``); targets are original readings only.
* Each site, lead, issue and half-hour has its own model. It is re-estimated at every issue on the
  most recent 56, 84 and 364 usable days and on all usable days so far. A day is usable when its
  own issue met the benchmark's eligibility rule and its readings had ended before the forecast
  issue.
* Continuous inputs and the target are scaled on the window by median and MAD, then asinh; dummies
  stay 0/1. λ minimises the AIC on the LARS path with the noise variance set to the variance of the
  scaled target, as ``LassoLarsIC(criterion="aic", noise_variance=var)`` (the fit of the other LEAR
  studies on this machine). The LEAR forecast is the mean of the four back-transformed forecasts,
  each kept between 0 and the highest reading of its half-hour in its window: the back-transform is
  exponential, and issue-day inputs far outside the window otherwise give forecasts up to 10^7 kWh.
* Quantiles: the benchmark's validation residual quantiles (``empirical_intervals``), as for the
  reference rules, from LEAR's own forecasts for the validation days.

The 48 half-hour models of one fit share the scaled inputs, so one Gram matrix serves all of them.
A compiled LARS-lasso follows scikit-learn's solver step by step and stops once no later knot can
have a lower AIC (the AIC is at least twice the number of inputs). A sample of fits is repeated
with scikit-learn's LassoLarsIC on the scaled data (data-matrix mode) and the differences stored.

    nice -n 19 .venv/bin/python code/scripts/hospital_forecast/lear.py fit --workers 8
    .venv/bin/python code/scripts/hospital_forecast/lear.py write
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from design import TZ, load, positions  # noqa: E402
from horizon_design import LEADS  # noqa: E402
from sklearn.linear_model import LassoLarsIC  # noqa: E402

WINDOWS = (56, 84, 364, 0)  # days; 0 means every usable day so far
ISSUE_SLOT = 32  # the reading of 16:00 to 16:30 is the last one available at a 16:30 issue
N_CONT = ISSUE_SLOT + 1 + 3 * 48  # 177 lagged readings
N_INPUTS = N_CONT + 7 + 1
BLOCKS = {
    "Issue day to 16:30": (0, ISSUE_SLOT + 1),
    "Day before the issue": (ISSUE_SLOT + 1, ISSUE_SLOT + 49),
    "Two days before the issue": (ISSUE_SLOT + 49, ISSUE_SLOT + 97),
    "Same weekday, latest complete": (ISSUE_SLOT + 97, N_CONT),
    "Weekday and bank holiday": (N_CONT, N_INPUTS),
}
MIN_ROWS = 28  # a half-hour model needs at least four weeks of target readings
MARGIN = 5  # knots after the stopping point may drop this many inputs and still not win
EPS = np.finfo(float).eps
CHECK_EVERY = 41  # every 41st fit of a task is repeated with LassoLarsIC at three half-hours
REFERENCE = "Lago, Marcjasz, De Schutter and Weron (2021), Applied Energy 293, 116983"


def day_matrices(a):
    """Readings by local day and clock slot; repeated autumn slots are averaged."""
    local = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ).tz_localize(None)
    days = local.normalize()
    day0 = days[0]
    index = np.asarray((days - day0).days, dtype=np.int64)
    slot = a["slot"].astype(np.int64)
    nd = int(index.max()) + 1

    def fold(x):
        ok = np.isfinite(x)
        total = np.zeros((nd, 48, x.shape[1]))
        count = np.zeros((nd, 48, x.shape[1]))
        np.add.at(total, (index, slot), np.where(ok, x, 0.0))
        np.add.at(count, (index, slot), ok)
        with np.errstate(invalid="ignore", divide="ignore"):
            return total / count

    hist, y = fold(a["hist"]), fold(a["y"])
    # The input history has a value at every half-hour, so only the clock hour skipped in spring
    # (and the partial last day) is missing. Interpolate it within the day.
    for d, s in zip(*np.nonzero(np.isnan(hist).any(axis=1)), strict=True):
        row = hist[d, :, s]
        ok = np.isfinite(row)
        hist[d, :, s] = np.interp(np.arange(48), np.flatnonzero(ok), row[ok])
    weekday = np.asarray((day0 + pd.to_timedelta(np.arange(nd), unit="D")).dayofweek)
    holiday = np.zeros(nd)
    np.maximum.at(holiday, index, a["calendar"][:, 4])
    # Issue-time eligibility of every day as an issue day, by the rule of horizon_design.at_lead.
    cut = np.full(nd, -1)
    rows = np.flatnonzero(slot == ISSUE_SLOT)
    cut[index[rows]] = rows
    counts = np.vstack(
        [np.zeros((1, a["y"].shape[1]), np.int32), np.cumsum(np.isfinite(a["y"]), 0, np.int32)]
    )
    c = np.where(cut >= 335, cut, 335)
    eligible = (
        (cut[:, None] >= 335)
        & (counts[c + 1] - counts[c - 335] >= 0.8 * 336)
        & (counts[c + 1] - counts[c - 47] > 0)
    )
    return dict(
        hist=hist,
        y=y,
        weekday=weekday,
        holiday=holiday,
        eligible=eligible,
        cut=cut,
        day0=day0,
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


@numba.njit(cache=True)
def _cholesky_row(gram, active, k, c, chol):
    """Solve chol[:k, :k] w = gram[active[:k], c]; return w·w (w is written to chol[k, :k])."""
    v = 0.0
    for i in range(k):
        t = gram[active[i], c]
        for q in range(i):
            t -= chol[i, q] * chol[k, q]
        chol[k, i] = t / chol[i, i]
        v += chol[k, i] * chol[k, i]
    return v


@numba.njit(cache=True)
def _solve(chol, k, rhs):
    """Solve (chol chol') x = rhs for the leading k x k block."""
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


@numba.njit(cache=True)
def aic_path(gram, xy, yy, n, sigma2, floor, margin):
    """Coefficients at the minimum-AIC knot of the LARS-lasso path (Efron et al. 2004).

    Mirrors scikit-learn's ``_lars_path_solver`` (method="lasso") step by step, with the
    correlation of a dropped input recomputed exactly (as in its data-matrix mode). The AIC
    is RSS / sigma2 + 2 df at every knot, as LassoLarsIC with ``noise_variance=sigma2``.
    No knot has a lower RSS than least squares, so every later knot has an AIC of at least
    ``floor`` (least-squares RSS / sigma2) plus twice its inputs; the path stops when that bound,
    less ``margin`` dropped inputs, reaches the best AIC so far.
    Returns (coefficients, 1 if the path ran to its end else 0, number of knots).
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
                # Degenerate input: scikit-learn zeroes its correlation and moves on.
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


def basis(centred):
    """Orthonormal basis of the centred inputs' column space, for the least-squares RSS bound.

    All left singular vectors are kept: a superfluous direction can only lower the bound (a
    later, still valid stop), never raise it. The Gram matrix is not used here because forming
    it squares the condition number of the collinear lags.
    """
    return np.linalg.svd(centred, full_matrices=False)[0]


def fit_window(x, y, x0, check_slots=()):
    """Forecast the 48 half-hours of one day from one calibration window."""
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
                gram_all = centred.T @ centred
                shared = (z.mean(axis=0), centred, gram_all, basis(centred))
            mean, zc, gram, span = shared
        else:
            mean = z[ok].mean(axis=0)
            zc = z[ok] - mean
            gram = zc.T @ zc
            span = None  # a separate SVD costs more than the rest of the path
        yc = zy - zy.mean()
        sigma2 = max(float(np.var(zy)), 1e-12)
        xy, yy = zc.T @ yc, float(yc @ yc)
        floor = 0.0 if span is None else max(yy - float(np.sum((span.T @ yc) ** 2)), 0.0) / sigma2
        beta, status[h], _ = aic_path(gram, xy, yy, len(zy), sigma2, floor, MARGIN)
        zhat = zy.mean() + (z0 - mean) @ beta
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
    points = np.full((len(origins), len(WINDOWS), 48), np.nan)
    df = np.zeros((len(origins), len(WINDOWS), 48), np.int16)
    status = np.zeros((len(origins), len(WINDOWS), 48), np.int8)
    rows = np.zeros((len(origins), len(WINDOWS)), np.int32)
    chosen = np.zeros((len(WINDOWS), 48, N_INPUTS), np.int32)
    checks = []
    fit = 0
    for i, target in enumerate(origins):
        # Calibration days ended before the issue: their last reading precedes the issue day.
        end = np.searchsorted(days, target - lead - 1, side="right")
        for w, window in enumerate(WINDOWS):
            begin = 0 if window == 0 else max(0, end - window)
            rows[i, w] = end - begin
            if end - begin < MIN_ROWS:
                status[i, w] = 2
                continue
            fit += 1
            slots = (0, 20, 36) if fit % CHECK_EVERY == 0 else ()
            p, c, s, ch = fit_window(x[begin:end], y[begin:end], x0[i], slots)
            points[i, w], status[i, w], df[i, w] = p, s, c.sum(axis=1)
            chosen[w] += c
            checks += [(w, *item) for item in ch]
    np.savez(
        path,
        origins=origins,
        points=points.astype("float32"),
        df=df,
        status=status,
        rows=rows,
        chosen=chosen,
        checks=np.array(checks, dtype=float).reshape(-1, 4),
        seconds=time.time() - start,
    )
    return lead, site, len(origins), time.time() - start


def frames(lead, k, a, out):
    from horizon_baselines import manifest

    frame = manifest("main", k, a, lead, out)
    return {part: frame.loc[frame.split.eq(part)] for part in ("validation", "test")}


def fit(workers, leads, sites):
    out, k, a = load("main")
    m = day_matrices(a)
    _M["m"] = m
    folder = out / "lear" / "fits"
    tasks = []
    for lead in leads:
        parts = frames(lead, k, a, out)
        for part in parts.values():
            target = np.asarray((part.day - m["day0"]).dt.days)
            # The meter cutoff at issue is the reading that ends at 16:30 on the issue day.
            np.testing.assert_array_equal(m["cut"][target - lead], part["last"].to_numpy())
        origins = pd.concat(parts.values())
        origins = origins.assign(target=np.asarray((origins.day - m["day0"]).dt.days))
        (folder / f"d{lead:02d}").mkdir(parents=True, exist_ok=True)
        for site, group in origins.groupby("j"):
            if sites and site not in sites:
                continue
            path = folder / f"d{lead:02d}" / f"site{site:03d}.npz"
            if not path.exists():
                tasks.append((lead, int(site), np.unique(group.target.to_numpy()), path))
    # Long tasks first keeps the pool busy until the end.
    tasks.sort(key=lambda t: -len(t[2]) * (1 + t[0] / 14))
    print(f"{len(tasks)} site-lead tasks", flush=True)
    start = time.time()
    context = multiprocessing.get_context("fork")
    with context.Pool(workers) as pool:
        for done, (lead, site, n, seconds) in enumerate(
            pool.imap_unordered(site_task, tasks), start=1
        ):
            print(
                f"{done}/{len(tasks)} lead {lead} site {site}: {n} origins, {seconds:.0f} s "
                f"({(time.time() - start) / 60:.1f} min)",
                flush=True,
            )


def window_max(m, site, lead, origins):
    """Highest original reading of each half-hour in each calibration window: (origins, windows, 48)."""
    days, _, y = examples(m, site, lead)
    top = np.full((len(origins), len(WINDOWS), 48), np.nan)
    for i, target in enumerate(origins):
        end = np.searchsorted(days, target - lead - 1, side="right")
        for w, window in enumerate(WINDOWS):
            begin = 0 if window == 0 else max(0, end - window)
            if end - begin >= MIN_ROWS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # a half-hour with no reading
                    top[i, w] = np.nanmax(y[begin:end], axis=0)
    return top


def assemble(part, lead, m, folder):
    """LEAR forecasts on the rows of one manifest part: (rows, windows, 48 clock slots).

    The asinh back-transform grows exponentially when the issue-day inputs lie far outside the
    window, so each window's forecast is kept between 0 and the highest reading of that half-hour
    in its window. Returns the forecasts and the number of window forecasts this changed.
    """
    target = np.asarray((part.day - m["day0"]).dt.days)
    points = np.full((len(part), len(WINDOWS), 48), np.nan, dtype="float32")
    clipped = 0
    for site in np.unique(part.j):
        with np.load(folder / f"d{lead:02d}" / f"site{site:03d}.npz") as f:
            rows = np.flatnonzero(part.j.to_numpy() == site)
            pos = pd.Index(f["origins"]).get_indexer(target[rows])
            assert (pos >= 0).all()
            raw = f["points"][pos].astype(float)
        top = window_max(m, site, lead, target[rows])
        bounded = np.clip(raw, 0, np.where(np.isnan(top), np.inf, top))
        clipped += int((np.isfinite(raw) & (bounded != raw)).sum() + np.isinf(raw).sum())
        points[rows] = bounded
    return points, clipped


def to_cases(part, a, slots48):
    """Map clock-slot forecasts to the benchmark's 50 case positions of each target day."""
    t, _ = positions(part)
    return np.take_along_axis(slots48, a["slot"][t].astype(int), axis=1)


def write(leads):
    from engineered_scores import SitePanel
    from horizon_baselines import empirical_intervals
    from windows import save_predictions

    out, k, a = load("main")
    m = day_matrices(a)
    folder = out / "lear"
    test_keys = k.loc[k.split.eq("test")].reset_index(drop=True)
    panel = SitePanel(test_keys, a)
    summary, window_rows, pairs = [], [], []
    chosen, fits = {}, {}
    for lead in leads:
        parts = frames(lead, k, a, out)
        val, test = parts["validation"], parts["test"]
        np.testing.assert_array_equal(test[["day", "site"]], test_keys[["day", "site"]])
        (vp, val_clipped), (tp, test_clipped) = (
            assemble(p, lead, m, folder / "fits") for p in (val, test)
        )
        missing = {
            name: int(np.isnan(p).all(axis=1).sum()) for name, p in (("val", vp), ("test", tp))
        }
        if any(missing.values()):
            raise ValueError(f"Lead {lead}: half-hours without any LEAR window {missing}")
        ensemble = {name: np.nanmean(p, axis=1) for name, p in (("val", vp), ("test", tp))}
        val50, test50 = to_cases(val, a, ensemble["val"]), to_cases(test, a, ensemble["test"])
        grid = empirical_intervals(val, test, a, np.maximum(val50, 0), np.maximum(test50, 0))
        destination = out / "horizons" / f"d{lead:02d}"
        save_predictions(destination, "lear", grid)
        np.savez_compressed(
            folder / f"points_d{lead:02d}.npz",
            validation=np.stack([to_cases(val, a, vp[:, w]) for w in range(len(WINDOWS))], 1),
            test=np.stack([to_cases(test, a, tp[:, w]) for w in range(len(WINDOWS))], 1),
            ensemble_validation=val50,
            ensemble_test=test50,
            windows=np.array(WINDOWS),
        )
        # Point error of each window and of the mean on the scored panel.
        blocks, variants = {}, {}
        # A window with too few usable days has no forecast; there it takes the LEAR mean.
        for w, window in enumerate(WINDOWS):
            variants[f"window_{window or 'all'}"] = to_cases(test, a, tp[:, w])
        variants["lear"] = test50
        for name, p in variants.items():
            gap = np.isnan(p[panel.mask])
            pred = np.maximum(np.where(gap, test50[panel.mask], p[panel.mask]), 0)
            if not np.isfinite(pred).all():
                raise ValueError(f"{name} lacks forecasts on scored readings at lead {lead}")
            blocks[name] = {"site_nmae": panel.collect(np.abs(pred - panel.y))}
            window_rows.append(
                dict(
                    lead=lead,
                    forecast=name,
                    filled_with_mean_pct=100 * gap.mean(),
                    site_nmae=panel.estimate("site_nmae", blocks[name]["site_nmae"]),
                    mae_kwh=np.abs(pred - panel.y).mean(),
                )
            )
        for name in variants:
            if name != "lear":
                for row in panel.compare(blocks["lear"], blocks[name]):
                    pairs.append(dict(lead=lead, model="lear", reference=name, **row))
        # Fit diagnostics over all LEAR fits for the test days.
        stats = {}
        for site in np.unique(test.j):
            with np.load(folder / "fits" / f"d{lead:02d}" / f"site{site:03d}.npz") as f:
                for key in ("df", "status", "rows", "checks", "seconds"):
                    stats.setdefault(key, []).append(f[key])
                chosen[lead] = chosen.get(lead, 0) + f["chosen"]
                fits[lead] = fits.get(lead, 0) + (f["status"] < 2).sum(axis=0)
        df, status = np.concatenate(stats["df"]), np.concatenate(stats["status"])
        rows, checks = np.concatenate(stats["rows"]), np.concatenate(stats["checks"])
        for w, window in enumerate(WINDOWS):
            fitted = status[:, w] < 2
            mine = checks[checks[:, 0] == w]
            summary.append(
                dict(
                    lead=lead,
                    window=window or "all",
                    origins=len(status),
                    clipped_validation=val_clipped,
                    clipped_test=test_clipped,
                    window_forecasts_validation=int(np.isfinite(vp).sum()),
                    window_forecasts_test=int(np.isfinite(tp).sum()),
                    mean_days=rows[:, w].mean(),
                    min_days=rows[:, w].min(),
                    fitted_halfhours_pct=100 * fitted.mean(),
                    mean_inputs=df[:, w][fitted].mean(),
                    median_inputs=np.median(df[:, w][fitted]),
                    p90_inputs=np.quantile(df[:, w][fitted], 0.9),
                    path_ended_pct=100 * (status[:, w] == 1)[fitted].mean(),
                    checks=len(mine),
                    check_max_abs_diff=mine[:, 1].max() if len(mine) else np.nan,
                    check_same_inputs_pct=100 * np.mean(mine[:, 2] == mine[:, 3])
                    if len(mine)
                    else np.nan,
                    cpu_seconds=float(np.sum(stats["seconds"])),
                )
            )
        print(
            lead, pd.DataFrame(window_rows).query("lead == @lead").round(3).to_string(), flush=True
        )
    pd.DataFrame(summary).to_csv(folder / "fit_summary.csv", index=False)
    pd.DataFrame(window_rows).to_csv(folder / "window_scores.csv", index=False)
    pd.DataFrame(pairs).to_csv(folder / "window_paired.csv", index=False)
    np.savez(
        folder / "selection.npz",
        leads=np.array(leads),
        windows=np.array(WINDOWS),
        chosen=np.stack([chosen[lead] for lead in leads]),
        fits=np.stack([fits[lead] for lead in leads]),
        block_names=np.array(list(BLOCKS)),
        block_edges=np.array(list(BLOCKS.values())),
    )
    protocol = dict(
        reference=REFERENCE,
        windows_days=[w or "all" for w in WINDOWS],
        inputs=N_INPUTS,
        blocks={name: list(edge) for name, edge in BLOCKS.items()},
        issue_slot=ISSUE_SLOT,
        min_target_days=MIN_ROWS,
        scaling="median and MAD/0.6745 on the window, then asinh; dummies 0/1",
        penalty="minimum AIC on the LARS-lasso path, noise variance = variance of scaled target",
        stopping=f"path stops when its inputs reach half the best AIC plus {MARGIN}",
        solver="compiled LARS-lasso (numba), checked against sklearn LassoLarsIC",
        quantiles="horizon_baselines.empirical_intervals with LEAR validation forecasts",
        ensemble="mean of the four windows' back-transformed forecasts",
        bounds="each window forecast kept between 0 and the window's highest reading of that "
        "half-hour (guards the exponential asinh back-transform)",
    )
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["fit", "write"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
    parser.add_argument("--sites", type=int, nargs="+", default=[])
    args = parser.parse_args()
    if args.step == "fit":
        fit(args.workers, args.leads, set(args.sites))
    else:
        write(args.leads)
