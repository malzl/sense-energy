"""Reproduce the anonymous aggregate tables for the coincident-peak analysis.

Run on one CPU from the repository root with .venv/bin/python -B
results/papers/clinical_forecasting/hierarchy/compute.py. The only files written
are the aggregate CSVs beside this script. Archived inputs stay read-only.
"""

import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import _paths as H  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
R = H.ROOT / "results/experiments/hospital_forecast_v2"
K = 28
MID = (np.arange(K) + 0.5) / K
LEVELS = H.TAU
ORIGIN = pd.Timestamp("2025-06-01")
N = 342
RIDGE = 10.0
ARMS = ("flag", "temperature")


def frame(rows, cases, hist, y, temp, holiday):
    """Same dates and target masks for each trust's direct and site-level fits."""
    first = cases["first"].to_numpy()[rows[:, 0]]
    last = cases["last"].to_numpy()[rows[:, 0]]
    sites = cases.j.to_numpy()[rows[0]]
    assert np.all(cases["first"].to_numpy()[rows] == first[:, None])
    assert (last == first - 16).all()
    dates = pd.DatetimeIndex(cases.day.to_numpy()[rows[:, 0]])
    day = (dates - ORIGIN).days.to_numpy()
    assert np.all(np.diff(day) > 0)

    def window(stop, n):
        i = stop[:, None] + np.arange(-n, 0)
        assert i.min() >= 0 and np.all(i.max(1) <= last)
        return hist[i[:, None, :], sites[None, :, None]].astype("float64")

    # Each site's rolling mean is measured through 16:30 on D-1.
    recent = window(last + 1, 336)
    level = recent.mean(axis=2)
    assert level.min() > 0
    # Forecast aggregate using only summed demand features. For temperature use the
    # mean of site forecasts weighted by their pre-issue weekly mean imports.
    weather = temp[rows].astype("float64")

    def total(x):
        return np.concatenate([x, x.sum(axis=1, keepdims=True)], axis=1)

    weather = total(weather * level[..., None]) / total(level)[..., None]
    target = total(y[first[:, None, None] + np.arange(48), sites[None, :, None]].astype("float64"))
    assert np.isfinite(target).all()
    level = total(level)
    target = np.concatenate([target, target.max(axis=2, keepdims=True)], axis=2)
    response = target / level[..., None]
    # Four six-hour bands for each completed historical day. Separate the issue day's
    # partial profile into three equal 11-slot bins. Neither feature sees beyond 16:30.
    f = [
        np.log(level[..., None]),
        total(recent[:, :, -33:].reshape(*recent.shape[:2], 3, 11).mean(-1)) / level[..., None],
    ]
    for lag in (2, 7, 14, 21, 28):
        past = total(window(first - (lag - 1) * 48, 48)) / level[..., None]
        f.append(past.reshape(*level.shape, 4, 12).mean(-1))
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    weekday = np.where(holiday[first] > 0, 6, dates.weekday.to_numpy())
    cal = np.column_stack(
        [np.eye(7)[weekday], holiday[first], holiday[first - 48], np.sin(angle), np.cos(angle)]
    )
    f.append(np.broadcast_to(cal[:, None], (*level.shape, cal.shape[-1])))
    calendar = np.concatenate(f, axis=-1)
    # Temperatures in degrees C. Two fixed hinge terms admit cooling and heating effects.
    issued = np.concatenate(
        [
            calendar,
            weather.reshape(*level.shape, 4, 12).mean(-1),
            np.maximum(14 - weather, 0).mean(-1, keepdims=True),
            np.maximum(weather - 20, 0).mean(-1, keepdims=True),
        ],
        axis=-1,
    )
    x = {"flag": calendar, "temperature": issued}
    return day, level, target, response, x


def ridge(x, target, day):
    """Expanding training set. Fit all outputs jointly with an unpenalised intercept."""
    test = day >= 0
    pred = np.full_like(target, np.nan)
    train_sizes = []
    for origin in range(0, N, 28):
        tr = day <= origin - 2
        issue = (day >= origin) & (day < origin + 28)
        if not issue.any():
            continue
        train_sizes.append(tr.sum())
        assert day[tr].max() <= day[issue].min() - 2
        for j in range(target.shape[1]):
            z = x[tr, j]
            avg, std = z.mean(0), z.std(0)
            std[std < 1e-8] = 1.0
            z = (z - avg) / std
            u = target[tr, j]
            centre = u.mean(0)
            beta = np.linalg.solve(z.T @ z + RIDGE * np.eye(z.shape[1]), z.T @ (u - centre))
            pred[issue, j] = centre + ((x[issue, j] - avg) / std) @ beta
    assert np.isfinite(pred[test]).all()
    return pred[test], train_sizes


def quant(samples):
    return H.interpolate(LEVELS, MID, np.sort(samples, axis=-1))


def ridge_scores(pred, level, target, response, current, donors, scale):
    err = response - pred
    # Indexing donors across the entire vector preserves simultaneous errors.
    sim = np.maximum(0, (pred[current, None] + err[donors]) * level[current, None, :, None])
    y = target[current, -1, :48]
    sites = sim[:, :, :-1, :48].sum(axis=2).transpose(0, 2, 1)
    direct = sim[:, :, -1, :48].transpose(0, 2, 1)
    # The direct comparison has a separate scalar peak regression. Also take the
    # maximum of the directly forecast half-hour paths to isolate this distinction.
    return {
        "sites": H.from_paths(y, sites, MID, scale),
        "direct": H.two_targets(y, quant(direct), quant(sim[:, :, -1, 48][:, None, :]), scale),
        "direct_path": H.from_paths(y, direct, MID, scale),
    }


def collect():
    cases = pd.read_parquet(R / "cases/d01.parquet")
    cases["row"] = np.arange(len(cases))
    score = cases.split.eq("test") & cases.eligible
    score_ix = np.full(len(cases), -1)
    score_ix[score] = np.arange(score.sum())
    roster = pd.read_csv(R / "roster.csv")
    groups = [g.sort_values("j") for _, g in roster.groupby("trust") if len(g) > 1]
    with np.load(R / "panel.npz") as a:
        hist, y, holiday = a["hist"], a["y"], a["holiday"]
    with np.load(R / "inputs/temperature_cases_d01.npz") as a:
        for k in ("day", "j", "first", "last"):
            assert np.array_equal(a[k], cases[k].to_numpy())
        assert a["complete"].all()
        temp = a["future"]
    archive = {k: np.load(R / f"forecasts/d01/{m}.npy", mmap_mode="r") for k, m in H.MODELS.items()}
    data = {}
    size = (N, len(groups))
    diversity = np.full(size, np.nan)
    ns = np.array([len(g) for g in groups])
    train_sizes = []
    complete = 0
    ages = []
    for r, g in enumerate(groups):
        subset = cases[
            cases.j.isin(g.j) & cases.eligible & cases.observed.eq(48) & ~cases.clock_change
        ]
        table = subset.pivot(index="day", columns="j", values="row").reindex(columns=g.j).dropna()
        rows = table.to_numpy(dtype=int)
        day, level, target, response, x = frame(rows, cases, hist, y, temp, holiday)
        test = day >= 0
        t = day[test]
        assert np.all(t < N)
        complete += len(t)
        # A D-1 day is still open at the 16:30 issue. D-2 is the newest possible donor.
        stop = np.searchsorted(t, t - 2, side="right")
        current = np.flatnonzero(stop >= K)
        donors = stop[current, None] - K + np.arange(K)
        assert donors.min() >= 0 and np.all(t[donors] <= t[current, None] - 2)
        ages.extend(t[current] - t[donors[:, 0]])
        dates = t[current]
        observed = target[test][:, :-1, :48]
        peaks = observed[current].max(-1).sum(axis=1)
        coincident = observed[current].sum(axis=1).max(-1)
        assert np.all(coincident <= peaks + 1e-6) and np.all(peaks > 0)
        diversity[dates, r] = 100 * (1 - coincident / peaks)
        scale = g.scale_kwh.to_numpy()

        def add(key, values, dates=dates, r=r):
            if key not in data:
                data[key] = np.full((*size, 2, len(H.STATS)), np.nan)
            data[key][dates, r] = values

        for arm in ARMS:
            pred, sizes = ridge(x[arm], response, day)
            train_sizes.extend(sizes)
            methods = ridge_scores(
                pred, level[test], target[test], response[test], current, donors, scale.sum()
            )
            for name, values in methods.items():
                add(("ridge", arm, name), values)
        qrows = score_ix[rows[test]]
        assert qrows.min() >= 0
        for (model, arm), saved in archive.items():
            q = np.maximum(saved[qrows].astype(float), 0)
            assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
            methods = H.evaluate(
                q, observed, current, donors, scale, H.SEED + r, model == "chronos"
            )
            for name, values in methods.items():
                add((model, arm, name), values)
    mask = np.isfinite(diversity)
    for a in data.values():
        assert np.all(np.isfinite(a) == mask[..., None, None])
    assert (mask.sum(), complete, mask.any(1).sum(), len(groups), ns.sum()) == (
        1924,
        2269,
        311,
        12,
        71,
    )
    panel = dict(
        sites=ns.sum(),
        trusts=len(groups),
        trust_days=N * len(groups),
        complete=complete,
        scored=mask.sum(),
        slots=mask.sum() * 48,
        dates=mask.any(1).sum(),
        min_days=mask.sum(0).min(),
        max_days=mask.sum(0).max(),
        min_train=min(train_sizes),
        max_train=max(train_sizes),
        median_oldest=np.median(ages),
        max_oldest=max(ages),
    )
    return data, diversity, ns, panel


def bootstrap(mask, block=14):
    n = len(mask)
    nb = int(np.ceil(n / block))
    w = np.random.default_rng(H.SEED).multinomial(nb, np.ones(nb) / nb, size=3999)[
        :, np.arange(n) // block
    ]
    den = w @ mask.astype(float)
    ok = np.all(den > 0, axis=1)

    def summary(a):
        assert np.array_equal(mask, np.isfinite(a))
        mean = np.nanmean(a, axis=0)
        draw = ((w[ok] @ np.nan_to_num(a)) / den[ok]).mean(axis=1)
        lo, hi = np.quantile(draw, [0.025, 0.975])
        omitted = (mean.sum() - mean) / (len(mean) - 1)
        return dict(
            estimate=mean.mean(),
            lo=lo,
            hi=hi,
            trusts_lower=(mean < 0).sum(),
            draws=ok.sum(),
            omit_min=omitted.min(),
            omit_max=omitted.max(),
        )

    return summary


def report(data, diversity, ns, panel):
    mask = np.isfinite(diversity)
    summary = bootstrap(mask)
    scores = []
    for (model, arm, method), values in data.items():
        for h, target in enumerate(H.TARGETS):
            row = dict(model=model, arm=arm, method=method, target=target)
            for m, stat in enumerate(H.STATS):
                stats = summary(values[..., h, m])
                row.update(
                    {stat: stats["estimate"], stat + "_lo": stats["lo"], stat + "_hi": stats["hi"]}
                )
            scores.append(row)
    pairs = []
    for b in (7, 14, 28):
        summary = bootstrap(mask, b)

        def compare(a, z, b=b, summary=summary):
            for h, target in enumerate(H.TARGETS):
                for m, stat in enumerate(["crps", "coverage80"]):
                    delta = data[a][..., h, m] - data[z][..., h, m]
                    pairs.append(
                        dict(
                            metric=stat,
                            a="_".join(a),
                            b="_".join(z),
                            target=target,
                            block_days=b,
                            **summary(delta),
                        )
                    )

        for arm in ARMS:
            compare(("ridge", arm, "direct_path"), ("ridge", arm, "direct"))
            compare(("chronos", arm, "empirical"), ("tree", arm, "empirical"))
            for method in ("direct", "direct_path"):
                compare(("ridge", arm, "sites"), ("ridge", arm, method))
            for method in ("sites", "direct", "direct_path"):
                compare(("chronos", arm, "empirical"), ("ridge", arm, method))
            for method in ("shared_exact", "shared", "shuffled_sites"):
                compare(("chronos", arm, "empirical"), ("chronos", arm, method))
        for method in ("empirical", "shared_exact", "shuffled_sites"):
            for ref in ("history", "flag", "climatology"):
                compare(("chronos", "temperature", method), ("chronos", ref, method))
        for method in ("sites", "direct", "direct_path"):
            compare(("ridge", "temperature", method), ("ridge", "flag", method))
        for ref in ("flag", "climatology"):
            compare(("tree", "temperature", "empirical"), ("tree", ref, "empirical"))
    diversity_rows = []
    for category, condition in (
        ("all", ns > 0),
        ("2", ns == 2),
        ("3–6", (ns >= 3) & (ns <= 6)),
        ("7–16", ns >= 7),
    ):
        d = diversity[:, condition]
        op = bootstrap(np.isfinite(d))
        avg = op(d)
        panel["diversity_" + category] = avg["estimate"]
        panel["diversity_lo_" + category] = avg["lo"]
        panel["diversity_hi_" + category] = avg["hi"]
        for x in np.arange(0, 31, 0.5):
            outcome = np.where(np.isnan(d), np.nan, 100 * (d > x))
            vals = op(outcome)
            diversity_rows.append(
                dict(
                    sites=category,
                    trusts=condition.sum(),
                    days=np.isfinite(d).sum(),
                    gap=x,
                    **{k: vals[k] for k in ("estimate", "lo", "hi")},
                )
            )
    for name, records in (
        ("sample", [panel]),
        ("scores", scores),
        ("pairs", pairs),
        ("diversity", diversity_rows),
    ):
        pd.DataFrame(records).to_csv(HERE / (name + ".csv"), index=False, float_format="%.8f")
    print(panel)


if __name__ == "__main__":
    report(*collect())
