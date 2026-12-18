"""Chronological development pilot for intervals at a held-out organisation.

Run with .venv/bin/python -B code/scripts/icml_2027/coverage.py.
Pass --peer-fallback to reproduce the first run with a peer fallback.
The hierarchical quantile weights follow Lee et al. (arXiv 2306.06342).
Here scores of other groups come from earlier dates, with no assertion of
hierarchical exchangeability or a next-day distribution-free guarantee.
"""

import argparse
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from experiments import OUT, panel
from headroom import base
from weather_pilot import START, STOP, cases, paths

WINDOW = 84
LEVELS = np.array([0.8, 0.9])
TARGETS = ("peak", "ramp")


def features(y):
    return np.stack((y.max(axis=-1), np.abs(np.diff(y, axis=-1)).max(-1)), axis=-1)


def archive(source):
    if source == "sense":
        assert pd.Timestamp("2024-06-01") == START and pd.Timestamp("2025-05-30") == STOP
        for group, y, q, hist in cases():
            key, x = next(paths(group, y, q, hist))
            assert key == "temp_pit" and group.day.max() <= STOP
            yield group.date.to_numpy(), group.trust.iloc[0], features(y), features(x.clip(min=0))
    else:
        dates, y, group, active, first = panel("uci", final=False)
        assert len(group) == 64 and dates.max() == pd.Timestamp("2013-12-30")
        for j, g in enumerate(group):
            d, ii, t, fc = base(dates, y[:, j], active, first)
            assert np.all(ii <= d[:, None] - 2)
            # Direct ridge forecasts of the two targets with 28 matched donors.
            values = fc[d, None, 49:51] + t[ii[:, :28], 49:51] - fc[ii[:, :28], 49:51]
            yield d - dates.get_loc(first), g, t[d, 49:51], values.clip(min=0)


def inputs(source):
    rows = list(archive(source))
    group = pd.factorize(np.array([r[1] for r in rows]))[0]
    assert (len(rows), len(np.unique(group))) == ((55, 14) if source == "sense" else (64, 64))
    day = np.concatenate([r[0] for r in rows])
    site = np.repeat(np.arange(len(rows)), [len(r[0]) for r in rows])
    y = np.concatenate([r[2] for r in rows])
    samples = np.concatenate([r[3] for r in rows])
    assert samples.shape == (len(day), 28, 2)
    assert np.isfinite(samples).all() and np.isfinite(y).all()
    # Use quantiles of the actual empirical forecast. Calibrate a single
    # multiplicative factor per target using the central 80% interval as scale.
    q = np.quantile(samples, [0.05, 0.1, 0.5, 0.9, 0.95], axis=1, method="inverted_cdf")
    center = q[2]
    left = (center - q[1]).clip(min=0.02)
    right = (q[3] - center).clip(min=0.02)
    score = np.maximum((y - center) / right, (center - y) / left)
    raw = np.stack([q[[1, 0]], q[[3, 4]]], axis=0).transpose(2, 3, 1, 0)
    return day, site, group[site], y, score, center, left, right, raw


def rank(n):
    # Integer arithmetic avoids floating-point rounding at integer ranks.
    return ((n + 1) * np.array([8, 9]) + 9) // 10


def local(score):
    if len(score) < 9:
        return None
    return np.sort(score, axis=0)[rank(len(score)) - 1].T


def peers(score, groups, n_groups, rng):
    """Three rules excluding every site of the target organisation.

    All groups are required to be present in the rolling calibration archive.
    A standard hierarchical quantile assigns each of the G-1 peer groups
    mass 1/G, and the final 1/G to infinity. The empirical comparison drops
    the extra atom and assigns each peer group mass 1/(G-1).
    """
    counts = np.bincount(groups, minlength=n_groups)
    assert (counts > 0).all() and LEVELS.max() * n_groups <= n_groups - 1
    empirical = np.empty((n_groups, 2, 2))
    hierarchy = np.empty_like(empirical)
    # A single random observation per peer cluster illustrates rank resolution.
    random_rank = None
    if rng is not None:
        pick = np.array([rng.choice(np.flatnonzero(groups == g)) for g in range(n_groups)])
        sampled = score[pick]
        random_rank = np.stack([local(np.delete(sampled, g, axis=0)) for g in range(n_groups)])
    for k in range(2):
        order = score[:, k].argsort()
        x = score[order, k]
        sorted_groups = groups[order]
        weights = 1 / counts[sorted_groups]
        for g in range(n_groups):
            # Zero contribution from every observation of the held-out trust.
            cdf = np.cumsum(weights * (sorted_groups != g))
            assert np.isclose(cdf[-1], n_groups - 1)
            tol = 1e-10
            empirical[g, k] = x[np.searchsorted(cdf, (n_groups - 1) * LEVELS - tol)]
            hierarchy[g, k] = x[np.searchsorted(cdf, n_groups * LEVELS - tol)]
    return empirical, hierarchy, random_rank


def calibrate(day, site, group, score, peer_fallback):
    rng = np.random.default_rng(2026121806)
    names = ("local28", "local84", "expanding", "peers", "hierarchical", "one_per_group", "blend")
    multipliers = {key: np.full((*score.shape, 2), np.nan) for key in names}
    counts = {key: 0 for key in names[:3]}
    cold = np.zeros(len(day), dtype=bool)
    masks = [np.flatnonzero(site == j) for j in np.unique(site)]
    evalmask = day >= WINDOW + 1
    for d in np.unique(day[evalmask]):
        target = np.flatnonzero(day == d)
        history = (day >= d - WINDOW - 1) & (day <= d - 2)
        assert day[history].max() <= d - 2
        a, b, c = peers(score[history], group[history], group.max() + 1, rng)
        for key, z in zip(names[3:6], (a, b, c), strict=True):
            multipliers[key][target] = z[group[target]]
        for i in target:
            rows = masks[site[i]]
            completed = rows[day[rows] <= d - 2]
            for key, window in zip(names[:3], (28, 84, None), strict=True):
                ix = completed if window is None else completed[day[completed] >= d - window - 1]
                adj = local(score[ix])
                if adj is None:
                    # An ordinary split rank at 90% can be infinite for n<9.
                    # Use expanding history. For fewer than nine available
                    # cases use the raw uncalibrated local forecast in run().
                    counts[key] += 1
                    adj = local(score[completed])
                    if adj is None:
                        cold[i] = True
                        adj = a[group[i]] if peer_fallback else np.ones((2, 2))
                multipliers[key][i] = adj
        multipliers["blend"][target] = 0.5 * (
            multipliers["local84"][target] + multipliers["peers"][target]
        )
    assert all(np.isfinite(v[evalmask]).all() for v in multipliers.values())
    return evalmask, multipliers, counts, cold


def metrics(bounds, y):
    lo, hi = np.moveaxis(bounds, -1, 0)
    assert (lo >= 0).all() and (hi >= lo).all()
    err = (lo - y[..., None]).clip(min=0) + (y[..., None] - hi).clip(min=0)
    width = hi - lo
    return np.stack([err == 0, width, width + 2 * err / (1 - LEVELS), y[..., None] > hi], axis=-1)


def bootstrap(day, group, values):
    """Equal group weights, then equal eligible cases within each group.

    Confidence limits use shared exponential multipliers by calendar block
    and group, conditional on the resulting intervals and calibration folds.
    """
    block = (day - day.min()) // 14
    n = group.max() + 1
    rng = np.random.default_rng(2026121813)
    g = rng.exponential(size=(2000, n))
    g /= g.sum(1, keepdims=True)
    time = rng.exponential(size=(2000, block.max() + 1))
    v = values.reshape(len(day), -1)
    means = []
    reps = np.zeros((len(g), v.shape[1]))
    for j in range(n):
        mask = group == j
        z = np.zeros((time.shape[1], v.shape[1]))
        np.add.at(z, block[mask], v[mask])
        total = time @ np.bincount(block[mask], minlength=time.shape[1])
        reps += (g[:, j] / total)[:, None] * (time @ z)
        means.append(v[mask].mean(0))
    return np.asarray(means).reshape(n, *values.shape[1:]), reps.reshape(len(g), *values.shape[1:])


def cqr(y, raw, day, site, group, keep):
    """Compare local and peer calibration using additive interval errors."""
    lo, hi = np.moveaxis(raw, -1, 0)
    error = np.maximum(lo - y[..., None], y[..., None] - hi)
    adjustments = {
        k: np.zeros_like(error) for k in ("local_cqr84", "peers_cqr84", "hierarchical_cqr84")
    }
    for d in np.unique(day[keep]):
        past = (day >= d - WINDOW - 1) & (day <= d - 2)
        ix = day == d
        for k in range(len(LEVELS)):
            empirical, hierarchical, _ = peers(
                error[past, :, k], group[past], group.max() + 1, None
            )
            adjustments["peers_cqr84"][ix, :, k] = empirical[group[ix], :, k]
            adjustments["hierarchical_cqr84"][ix, :, k] = hierarchical[group[ix], :, k]
    for j in np.unique(site):
        positions = np.flatnonzero(site == j)
        for i in positions[keep[positions]]:
            past = positions[day[positions] <= day[i] - 2]
            window = past[day[past] >= day[i] - WINDOW - 1]
            if len(window) < 9:
                window = past
            if len(window) < 9:
                continue
            assert np.max(day[window]) <= day[i] - 2
            q = np.sort(error[window], axis=0)
            adjustments["local_cqr84"][i] = q[rank(len(window)) - 1, :, np.arange(2)].T
    for name, adjust in adjustments.items():
        # A negative score shrinks the interval. Clip at a singleton.
        adjust = np.maximum(adjust, (lo - hi) / 2)
        lower = (lo - adjust).clip(min=0)
        yield name, np.stack([lower, np.maximum(lower, hi + adjust)], axis=-1)[keep]


def run(source, peer_fallback):
    day, site, group, y, score, center, left, right, raw = inputs(source)
    keep, mults, counts, cold = calibrate(day, site, group, score, peer_fallback)
    vals = {"raw": metrics(raw[keep], y[keep])}
    for key, v in mults.items():
        factor = v[keep]
        lo = center[keep, :, None] - left[keep, :, None] * factor
        hi = center[keep, :, None] + right[keep, :, None] * factor
        bounds = np.stack([lo.clip(min=0), hi], axis=-1)
        if not peer_fallback and key in ("local28", "local84", "expanding", "blend"):
            bounds[cold[keep]] = raw[keep & cold]
        vals[key] = metrics(bounds, y[keep])
    if not peer_fallback:
        for key, bounds in cqr(y, raw, day, site, group, keep):
            vals[key] = metrics(bounds, y[keep])
        counts["local_cqr84"] = counts["local84"]
    groupwise, rep = bootstrap(day[keep], group[keep], np.stack(list(vals.values()), axis=1))
    point = groupwise.mean(0)
    n = len(groupwise)
    ref = list(vals).index("local84")
    rows = []
    for i, name in enumerate(vals):
        for j, target in enumerate(TARGETS):
            for k, level in enumerate(LEVELS):
                row = dict(
                    source=source,
                    method=name,
                    target=target,
                    nominal=level,
                    cases=keep.sum(),
                    series=len(np.unique(site[keep])),
                    groups=n,
                    evaluation_days=len(np.unique(day[keep])),
                    fallback=counts.get(name, counts["local84"] if name == "blend" else 0),
                    rank_one_per_group=rank(n - 1)[k],
                    rank_fraction=rank(n - 1)[k] / n,
                    peer_level_with_infinity=n * level / (n - 1),
                    groups_at_nominal=(groupwise[:, i, j, k, 0] >= level).sum(),
                    groups_beating_local84=(
                        groupwise[:, i, j, k, 2] < groupwise[:, ref, j, k, 2]
                    ).sum(),
                )
                for h, metric in enumerate(["coverage", "width", "interval_score", "above"]):
                    p = point[i, j, k, h]
                    draws = rep[:, i, j, k, h]
                    row[metric] = p
                    row[metric + "_lo"], row[metric + "_hi"] = np.quantile(draws, [0.025, 0.975])
                    row[metric + "_diff"] = p - point[ref, j, k, h]
                    row[metric + "_diff_lo"], row[metric + "_diff_hi"] = np.quantile(
                        draws - rep[:, ref, j, k, h], [0.025, 0.975]
                    )
                    if not peer_fallback:
                        cqr_ref = list(vals).index("local_cqr84")
                        row[metric + "_vs_cqr"] = p - point[cqr_ref, j, k, h]
                        row[metric + "_vs_cqr_lo"], row[metric + "_vs_cqr_hi"] = np.quantile(
                            draws - rep[:, cqr_ref, j, k, h], [0.025, 0.975]
                        )
                rows.append(row)
    result = pd.DataFrame(rows)
    print(
        result.loc[
            result.nominal == 0.9,
            [
                "source",
                "target",
                "method",
                "cases",
                "fallback",
                "coverage",
                "width",
                "interval_score",
                "groups_at_nominal",
            ],
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peer-fallback", action="store_true")
    args = parser.parse_args()
    file = "coverage_peer_fallback.csv" if args.peer_fallback else "coverage.csv"
    OUT.mkdir(exist_ok=True, parents=True)
    reports = []
    for source in ("sense", "uci"):
        reports.append(run(source, args.peer_fallback))
        pd.concat(reports).to_csv(OUT / file, index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
