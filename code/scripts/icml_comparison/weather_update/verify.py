"""Paired comparisons of temperatures on the original NOAA evaluation hours."""

import argparse
import datetime as dt
import sys
import warnings

import numpy as np
import pandas as pd
from cases import BASE, OUT, PAPER, ROOT, index, observations, plan

sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/recall"))
import forecast_transfer as ft
import issue_summary as iss

W = np.array([0.15] + [0.1] * 7 + [0.15])
C = 2 * np.cumsum(W) - 1 - W
LEVELS = np.arange(1, 10) / 10
METHODS = ["separate", "early", "late", "pooled"]


def score(error, correction):
    # loss for the observations, expressed in residual coordinates
    dev = correction - error[..., None]
    return np.sum((np.abs(dev) - correction * C) * W, axis=-1).mean(-1)


def archive():
    y, offset = observations()
    d, j = index(y)
    jobs = plan()
    targets = np.array([t for t, ix in jobs])
    values = np.full((76, 64, 2, 49), np.nan)
    grid = np.full((64, 2), np.nan)
    missing = []
    for i, (day, ix) in enumerate(jobs):
        for k, cycle in enumerate([0, 12]):
            origin = dt.datetime(2025, 1, 1, tzinfo=dt.UTC) + dt.timedelta(
                days=int(day) - 1, hours=cycle
            )
            path = OUT / "ifs" / f"{origin:%Y%m%d%H}.npz"
            if not path.exists():
                missing.append(origin.strftime("%Y%m%d%H"))
                continue
            with np.load(path) as f:
                assert np.array_equal(f["idx"], ix)
                assert int(f["start"]) == int(origin.timestamp())
                np.testing.assert_array_equal(
                    f["valid"], int(origin.timestamp()) + (24 - cycle + np.arange(49)) * 3600
                )
                hit = np.isfinite(grid[ix, 0])
                np.testing.assert_allclose(grid[ix][hit], f["grid"][hit], atol=1.0e-4)
                grid[ix] = f["grid"]
                values[i, ix, k] = f["temp"]
    print("Unavailable cycles", missing, flush=True)
    truth = y[targets[:, None] * 24 + np.arange(48)].transpose(0, 2, 1)
    times = offset[targets[:30, None] * 24 + np.arange(48)].transpose(0, 2, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        delta = np.nanmedian(times, axis=(0, 2))
    delta = np.nan_to_num(delta, nan=0.0)
    assert (delta >= 0).all() and (delta < 1).all()
    assert targets[29] * 24 + 47 < targets[30] * 24 - 15
    early = values[..., :-1]
    interp = early + delta[None, :, None, None] * (values[..., 1:] - early)
    a = np.searchsorted(targets, d)
    assert np.array_equal(targets[a], d)
    np.testing.assert_array_equal(truth[a, j], y[d[:, None] * 24 + np.arange(48), j[:, None]])
    ok = np.isfinite(interp[a, j]).all((1, 2))
    print(
        "Later cases",
        ok.sum(),
        "of",
        len(j),
        "median minute",
        np.median(delta[np.unique(j)]) * 60,
        flush=True,
    )
    return truth, targets, [(truth[:, :, None] - v) for v in (interp, early)], a[ok], j[ok], ok


def calibration(errors):
    a = errors.copy()
    # Restrict both estimates to the same observations.
    a[~np.broadcast_to(np.isfinite(a).all(2, keepdims=True), a.shape)] = np.nan

    def quantile(x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.nanquantile(x, LEVELS, axis=0).transpose(1, 2, 0)
            back = np.nanquantile(x, LEVELS, axis=(0, 1)).T
        count = np.isfinite(x).sum(0)
        return np.where((count < 12)[..., None], back[None], q)

    e = quantile(a[:, :, 0])
    late = quantile(a[:, :, 1])
    p = quantile(np.concatenate([a[:, :, 0], a[:, :, 1]]))
    assert np.isfinite(np.stack([e, late, p])).all()
    return dict(
        separate=np.stack([e, late], 1),
        early=np.stack([e, e], 1),
        late=np.stack([late, late], 1),
        pooled=np.stack([p, p], 1),
    )


def boot(x, group, day):
    if x.ndim == 2:
        x = np.broadcast_to(x, (4, *x.shape))
    return iss.estimators(x, group, day)


def add(rows, label, z):
    for key, v in z.items():
        stats = iss.statistic(v)
        rows.append(
            dict(method=label, measure=key, mean=stats["mean"], lo=stats["lo"], hi=stats["hi"])
        )


def earlier(err, days):
    rows = []
    i, j = np.nonzero(np.isfinite(err).all((2, 3)))
    fits = []
    for fold in np.array_split(np.arange(30), 5):
        keep = ~np.isin(np.arange(30), fold)
        fits.append((keep, calibration(err[keep])))
    for mode in METHODS:
        train = held = 0
        for keep, fit in fits:
            q = fit[mode]
            s = score(err[i, j], q[j])
            train += s * keep[i, None] / 4
            held += s * (~keep[i, None])
        u, v, w, x = boot(np.column_stack([train, held]), j, days[i]).T
        delta = (w - x) - (u - v)
        np.testing.assert_allclose(delta, (w - u) - (x - v), atol=1.0e-9)
        add(
            rows,
            mode,
            dict(
                included=iss.gain(u, v),
                withheld=iss.gain(w, x),
                gap_pp=iss.gain(w, x) - iss.gain(u, v),
                difference=delta,
            ),
        )
    print("Calibration comparison", len(i), len(set(j)), len(set(i)))
    values = pd.DataFrame(rows)
    print(values[values.measure == "gap_pp"].round(3).to_string(index=False))
    values.to_csv(PAPER / "calibration.csv", index=False)


def paired(old, n):
    t = []
    h = []
    late = []
    for r in range(4):
        a = b = c = 0
        for i in range(5):
            tr, va, te, seed = ft.design(old, r, i)
            with np.load(OUT / "fits" / f"noaa_{r}_{i}_observed.npz") as f:
                for k, v in dict(train=tr, val=va, test=te, seed=seed).items():
                    np.testing.assert_array_equal(f[k], v)
                scores = f["cr"].astype(float)
                np.testing.assert_allclose(
                    f["trace"], scores[:, va.repeat(2)].mean((1, 2)), atol=3e-6
                )
                k = int(f["at"]) // 100
                assert k == np.argmin(f["trace"]) and f["per_day"].sum() == 1600 * k
                assert k == 0 or f["per_day"].min() > 0
                a += scores[k] * tr.repeat(2)[:, None] / 3
                b += scores[k] * te.repeat(2)[:, None]
                assert f["future"].shape == (n, 2)
                c += f["future"].astype(float) / 5
        t.append(a)
        h.append(b)
        late.append(c)
    return tuple(np.stack(v) for v in (t, h, late))


def bolt(d, j, ok):
    sys.path.insert(0, str(BASE / "issue_extension"))
    from issue_weather import episodes

    (raw, _, _, group, day), (seq, fj, _, _, fd) = episodes()
    np.testing.assert_array_equal(d, fd[ok])
    np.testing.assert_array_equal(j, fj[ok])
    assert len(raw) == 204 and len(fj) == 969
    with np.load(BASE / "issue_weather/noaa-initial.npz") as f:
        scores = {"pretrained": boot(f["future"][ok][:, [1, -1]].astype(float), j, d)}
    rows = []
    same = {}
    for arm in [*iss.ARMS, "both"]:
        if arm == "both":
            t, h, late = paired(len(raw), len(fj))
        else:
            (t, h, late), _ = iss.collect(BASE, "noaa", "bolt", arm, len(raw) * 2, len(fj), same)
        scores[arm] = boot(late[:, ok][:, :, [0 if arm == "both" else 1, -1]], j, d)
        v = np.concatenate([t, h], axis=2)
        a, b, c, e = boot(
            v[
                :,
                :,
                [
                    0 if arm == "both" else 1,
                    t.shape[2] - 1,
                    t.shape[2] + (0 if arm == "both" else 1),
                    v.shape[2] - 1,
                ],
            ],
            group.repeat(2),
            day.ravel(),
        ).T
        add(
            rows,
            arm,
            dict(
                included=iss.gain(a, b),
                withheld=iss.gain(c, e),
                gap_pp=iss.gain(c, e) - iss.gain(a, b),
            ),
        )
    pd.DataFrame(rows).to_csv(PAPER / "bolt.csv", index=False)
    return scores


def analyze(ifs_only):
    truth, day, err, a, j, ok = archive()
    assert ok.mean() >= 0.90
    np.testing.assert_array_equal(np.isfinite(err[0][a, j]), np.isfinite(err[1][a, j]))
    calc = {}
    for k, x in enumerate(err):
        sfx = "" if k == 0 else "_on_hour"
        q = calibration(x[:30])
        for method, Q in q.items():
            calc[method + sfx] = boot(score(x[a, j], Q[j]), j, day[a])
        calc["mae" + sfx] = boot(np.abs(x[a, j]).mean(-1), j, day[a])
        if k == 0:
            earlier(x[:30], day[:30])
            count = np.isfinite(x[:30]).all(2).sum(0)
            print("Forecast hours using pooled fallback", np.mean(count[j] < 12))
    if not ifs_only:
        networks = bolt(day[a], j, ok)
        calc.update(networks)
    result = []
    for method, s in calc.items():
        e, m = s.T
        z = dict(early=e, midnight=m, reduction=e - m, percent=iss.gain(e, m))
        if not method.startswith("mae"):
            z.update(early_vs_ifs=e - calc["separate"][:, 0], mid_vs_ifs=m - calc["separate"][:, 1])
            if not ifs_only:
                z.update(
                    early_vs_pretrained=iss.gain(calc["pretrained"][:, 0], e),
                    mid_vs_pretrained=iss.gain(calc["pretrained"][:, 1], m),
                )
        add(result, method, z)
    res = pd.DataFrame(result)
    print(res.pivot(index="method", columns="measure", values="mean").round(3).to_string())
    res.to_csv(PAPER / ("ifs.csv" if ifs_only else "later.csv"), index=False)
    print("Coverage", len(j), len(set(j)), len(set(a)))
    pd.DataFrame(
        dict(
            day=day[30:],
            available=np.bincount(a, minlength=76)[30:],
            eligible=np.bincount(np.searchsorted(day, index()[0]), minlength=76)[30:],
        )
    ).to_csv(PAPER / "coverage.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ifs-only", action="store_true")
    analyze(ap.parse_args().ifs_only)
