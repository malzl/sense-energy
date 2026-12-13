"""Calibrate archived Chronos marginal quantiles using completed earlier hospital imports."""

import argparse

import numpy as np
import pandas as pd
from copula_dates import historical_issues
from design import DATES, load, positions
from horizon_design import LEADS, TZ, at_lead, path_for
from horizon_joint import eligibility
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from spatial import LEVELS
from uncertainty import crps
from windows import save_predictions

PRIOR_DAYS = 14
NORMAL = ndtri(LEVELS)
NORMAL_WIDTH = ndtri(0.90) - ndtri(0.10)


def inputs(keys, q, a):
    t, valid = positions(keys)
    j = keys.j.to_numpy()
    y = np.where(valid, a["y"][t, j[:, None]], np.nan)
    daytype = (keys.day.dt.dayofweek >= 5) | keys.holiday
    cells = (a["slot"][t] // 12 + daytype.to_numpy()[:, None] * 4).astype(int)
    return dict(y=y, q=q, j=j, cell=cells, day=keys.day.to_numpy(dtype="datetime64[D]"))


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def concat(first, second):
    return {k: np.concatenate([first[k], second[k]]) for k in first}


def spread(q, floor):
    # The 10th and 90th percentiles yield a Gaussian-equivalent issued spread.
    return np.maximum((q[..., 11] - q[..., 1]) / NORMAL_WIDTH, floor)


def site_scales(data, sites):
    j = np.broadcast_to(data["j"][:, None], data["y"].shape)
    valid = np.isfinite(data["y"])
    total = np.bincount(j[valid], weights=data["y"][valid], minlength=sites)
    n = np.bincount(j[valid], minlength=sites)
    return np.maximum(
        np.divide(total, n, out=np.full_like(total, total.sum() / n.sum()), where=n > 0), 0.1
    )


def gaussian_fit(y, med, sd, initial):
    # mu = m + a + b(m-1); sigma² = c² + d²s² in units of historical mean site import.
    def objective(params):
        a, b, c, d = params
        mu = med + a + b * (med - 1)
        scale = np.sqrt(c * c + (d * sd) ** 2)
        z = (y - mu) / scale
        twice_cdf = 2 * ndtr(z) - 1
        spread_grad = np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2) - 1 / np.sqrt(np.pi)
        value = (scale * (z * twice_cdf + spread_grad)).mean()
        gradient = np.array(
            [
                -twice_cdf.mean(),
                (-twice_cdf * (med - 1)).mean(),
                (spread_grad * c / scale).mean(),
                (spread_grad * d * sd**2 / scale).mean(),
            ]
        )
        return value, gradient

    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-1.0, 1.0), (-0.95, 1.0), (0.002, 2.0), (0.01, 5.0)],
        options={"maxiter": 100},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"EMOS location/scale fit failed: {result.message}")
    return result.x


def emos_fit(data, scale):
    y = data["y"] / scale[data["j"], None]
    q = data["q"] / scale[data["j"], None, None]
    m, s = q[..., 6], spread(q, 0.01)
    valid = np.isfinite(y)
    rows, slots = np.where(valid)
    rng = np.random.default_rng(413)
    draw = np.sort(rng.choice(len(rows), min(40000, len(rows)), replace=False))
    ij = rows[draw], slots[draw]
    initial = gaussian_fit(y[ij], m[ij], s[ij], [0, 0, 0.1, 1])
    parameters = np.tile(initial, (len(scale), 1))
    for j in np.unique(data["j"]):
        ix = np.flatnonzero(data["j"] == j)
        use = valid[ix]
        days = use.any(axis=1).sum()
        if days < 8:
            continue
        local = gaussian_fit(y[ix][use], m[ix][use], s[ix][use], initial)
        w = days / (days + PRIOR_DAYS)
        parameters[j] = w * local + (1 - w) * initial
    return parameters


def emos_predict(data, scale, parameters):
    j = data["j"]
    q = data["q"]
    a, b, c, d = parameters[j].T
    m = q[..., 6]
    mu = m + a[:, None] * scale[j, None] + b[:, None] * (m - scale[j, None])
    s = np.sqrt(
        (scale[j, None] * c[:, None]) ** 2 + (d[:, None] * spread(q, 0.01 * scale[j, None])) ** 2
    )
    return np.maximum(mu[..., None] + s[..., None] * NORMAL, 0).astype("float32")


def residual_fit(data, scale):
    q = data["q"]
    z = (data["y"] - q[..., 6]) / spread(q, 0.01 * scale[data["j"], None])
    pooled = np.quantile(z[np.isfinite(z)], LEVELS)
    values = np.tile(pooled, (len(scale), 8, 1))
    for j in np.unique(data["j"]):
        ix = data["j"] == j
        local = z[ix]
        valid = np.isfinite(local)
        days = valid.any(axis=1).sum()
        if days == 0:
            continue
        w = days / (days + PRIOR_DAYS)
        prior = (1 - w) * pooled + w * np.quantile(local[valid], LEVELS)
        cells = data["cell"][ix]
        for c in range(8):
            use = valid & (cells == c)
            n = use.any(axis=1).sum()
            w = n / (n + PRIOR_DAYS)
            values[j, c] = (1 - w) * prior + w * np.quantile(local[use], LEVELS) if n else prior
    return values


def residual_predict(data, scale, standardized):
    q = data["q"]
    s = spread(q, 0.01 * scale[data["j"], None])
    z = standardized[data["j"][:, None], data["cell"]]
    return np.maximum(q[..., 6, None] + s[..., None] * z, 0).astype("float32")


def val_score(data, q):
    obs = data["y"]
    valid = np.isfinite(obs)
    js = np.broadcast_to(data["j"][:, None], obs.shape)[valid]
    y = obs[valid]
    loss = np.bincount(js, weights=crps(y, q[valid]))
    denom = np.bincount(js, weights=y)
    return 100 * (loss[denom > 0] / denom[denom > 0]).mean()


def train_history(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    hist = historical_issues(k).reset_index(drop=True)
    cutoff = at_lead(test, a, max(LEADS)).issue.min()
    closed = (hist.day + pd.Timedelta(days=1)).dt.tz_localize(TZ) <= cutoff
    mask = closed.to_numpy() & eligibility(hist, a)
    return out, a, test, hist, mask, cutoff


def fit_predict(data, future, sites):
    scale = site_scales(data, sites)
    return {
        "emos": emos_predict(future, scale, emos_fit(data, scale)),
        "residual": residual_predict(future, scale, residual_fit(data, scale)),
    }


def run(study):
    from engineered_scores import SitePanel

    out, a, test, hist, hmask, cutoff = train_history(study)
    dest = out / "engineering"
    dest.mkdir(exist_ok=True)
    panel = SitePanel(test, a)
    sites = a["y"].shape[1]
    dates = np.unique(hist.day[hmask])
    val_start = pd.Timestamp(dates[len(dates) * 2 // 3])
    # Make the selection holdout a forecast replay at D-14 too.
    val_issue = (
        val_start - pd.Timedelta(days=14) + pd.Timedelta(hours=16, minutes=30)
    ).tz_localize(TZ)
    hkeys = hist.loc[hmask]
    fmask = ((hkeys.day + pd.Timedelta(days=1)).dt.tz_localize(TZ) <= val_issue).to_numpy()
    vmask = hkeys.day.ge(val_start).to_numpy()
    srows, prows, vrows, audits = [], [], [], []
    for h in LEADS:
        native = np.load(path_for(out, "chronos2_load", h))
        past = inputs(hkeys, np.load(path_for(out, "chronos2_load", h, history=True))[hmask], a)
        target = inputs(test, native, a)
        fit, val = subset(past, fmask), subset(past, vmask)
        voll = fit_predict(fit, val, sites)
        options = [(val_score(val, val["q"]), "raw", 0.0)]
        for model, q in voll.items():
            for w in [0.5, 1.0]:
                options.append((val_score(val, (1 - w) * val["q"] + w * q), model, w))
        best, kind, weight = min(options, key=lambda c: c[0])
        for obj, m, w in options:
            vrows.append(
                dict(
                    lead=h,
                    model=m,
                    blend=w,
                    site_ncrps=obj,
                    selected=(m == kind and w == weight),
                    fit_dates=len(np.unique(fit["day"])),
                    fit_end=str(fit["day"].max()),
                    first_validation_issue=val_issue.isoformat(),
                    validation_start=val_start,
                    validation_end=str(val["day"].max()),
                    validation_dates=len(np.unique(val["day"])),
                    earliest_test_issue=cutoff.isoformat(),
                )
            )
        models = {"raw": native, **fit_predict(past, target, sites)}
        models["selected"] = (1 - weight) * native + weight * models[kind]
        # Refresh a frozen past-only fit every 28 local calendar days. Within a batch
        # all prior labels must have ended before its earliest issue. Only scheduled
        # test dates and metering contexts available at the same lead enter updates.
        orig = at_lead(test, a, h)
        local_issues = orig.issue.dt.tz_localize(None).dt.normalize()
        months = ((local_issues - local_issues.min()).dt.days // 28).to_numpy()
        close = (test.day + pd.Timedelta(days=1)).dt.tz_localize(TZ)
        rolling = np.empty_like(native)
        for group in np.unique(months):
            batch = months == group
            earliest = orig.issue[batch].min()
            eligible = (test.scheduled & orig.eligible & close.le(earliest)).to_numpy()
            if np.any(eligible):
                older = concat(past, subset(target, eligible))
                sc = site_scales(older, sites)
                rolling[batch] = residual_predict(
                    subset(target, batch), sc, residual_fit(older, sc)
                )
            else:
                rolling[batch] = models["residual"][batch]
            last_outcome = (
                max(hkeys.day.max(), test.day[eligible].max())
                if eligible.any()
                else hkeys.day.max()
            )
            assert (last_outcome + pd.Timedelta(days=1)).tz_localize(TZ) <= earliest
            audits.append(
                dict(
                    lead=h,
                    update=int(group),
                    first_issue=earliest.isoformat(),
                    last_outcome=last_outcome,
                    base_dates=len(dates),
                    added_dates=test.day[eligible].nunique(),
                    added_site_days=eligible.sum(),
                    target_dates=test.day[batch].nunique(),
                )
            )
        models["rolling_residual"] = rolling
        blocks = {}
        for name, q in models.items():
            if name != "raw":
                save_predictions(dest, f"cal_d{h:02d}_{name}", q)
            result, blocks[name] = panel.evaluate(q)
            srows.append(dict(lead=h, model=name, **result))
        for name, b in blocks.items():
            refs = ["raw"] if name != "raw" else []
            if name == "rolling_residual":
                refs.append("residual")
            for ref in refs:
                prows.extend(
                    dict(lead=h, model=name, reference=ref, **r)
                    for r in panel.compare(b, blocks[ref])
                )
        print(study, h, kind, weight, "marginals complete", flush=True)
    for name, rows in [
        ("site", srows),
        ("site_paired", prows),
        ("validation", vrows),
        ("support", audits),
    ]:
        path = dest / f"cal_{name}.csv"
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", choices=list(DATES), nargs="+")
    for cohort in parser.parse_args().studies:
        run(cohort)
