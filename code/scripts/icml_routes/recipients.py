"""Public follow-up. Every sensor serves once as a permanently delayed target.

Compare selecting feeds for the entire network, selecting for the actual
recipients, and alternating feeds to use packets retained from the last step.
All alternatives use the same ridge fit for their available information.
"""

import argparse
from pathlib import Path

import numpy as np
from sensors import PANELS, ROOT, errors, greedy, read, residuals


def ranked_correlation(z, y, pool, k):
    """Fixed marginal association baseline. No adjustment for the stale panel."""
    z = z / np.linalg.norm(z, axis=0).clip(1e-12)
    y = y / np.linalg.norm(y, axis=0).clip(1e-12)
    value = ((z.T @ y) ** 2).reshape(-1, 2, y.shape[1]).sum((1, 2))
    return pool[np.argsort(-value[pool])[:k]]


def error_on(model, rows, receivers, selected, previous):
    """Retain just the t-2 packet from previously accelerated feeds."""
    c, b, f, r = model
    idx = np.union1d(2 * previous, np.r_[2 * selected, 2 * selected + 1])
    coef = np.linalg.solve(c[np.ix_(idx, idx)], b[np.ix_(idx, receivers)])
    return r[np.ix_(rows, receivers)] - f[np.ix_(rows, idx)] @ coef


def forecast_schedule(model, rows, receivers, first, second):
    # Start with an empty cache. A new packet brings both t-1 and t-2.
    result = np.empty((len(rows), len(receivers)))
    result[:1] = error_on(model, rows[:1], receivers, first, first)
    result[1::2] = error_on(model, rows[1::2], receivers, second, first)
    result[2::2] = error_on(model, rows[2::2], receivers, first, second)
    return result


def regime_choices(model, train, state, penalty):
    """Estimate incremental value within each state, with 25% global shrinkage."""
    c, b, f, r = model
    result = []
    for level in range(state.max() + 1):
        i = train & (state == level)
        assert i.any()
        cov = f[i].T @ f[i] / i.sum() + penalty * np.eye(len(c))
        cross = f[i].T @ r[i] / i.sum()
        result.append((0.75 * cov + 0.25 * c, 0.75 * cross + 0.25 * b))
    return result


def conditional_errors(model, rows, receivers, pool, k, state, objectives):
    # Identical global decoder for a given set of observed packets under
    # every policy. Only the choice of packets changes with the state.
    choices = [greedy(c, b[:, receivers], pool, k) for c, b in objectives]
    current = state[rows]
    previous = np.r_[current[:1], current[:-1]]
    out = np.empty((len(rows), len(receivers)))
    for now, before in np.unique(np.column_stack([current, previous]), axis=0):
        i = (current == now) & (previous == before)
        out[i] = error_on(model, rows[i], receivers, choices[now], choices[before])
    return out


def compare(name, args):
    config = PANELS[name]
    arrays, train, valid, hold = read(args.root, config)
    x, z, y = arrays
    n = y.shape[1]
    sensors = np.arange(n)
    k = max(1, round(0.1 * n))
    val_loss = np.inf
    for lam in (0.001, 0.01, 0.1, 1.0, 10.0):
        fit = residuals(arrays, train, lam)
        loss = np.mean(fit[3][valid] ** 2) + np.mean(errors(fit, valid, sensors) ** 2)
        if loss < val_loss:
            val_loss, model, penalty = loss, fit, lam
    c, b, f, r = model
    rows = np.flatnonzero(hold)
    rng = np.random.default_rng(args.seed)
    groups = np.array_split(rng.permutation(n), 5 if n >= 10 else n)
    print(f"{name}, {n} series, {len(groups)} groups, K={k}")
    pred = {
        key: np.zeros((len(rows), n))
        for key in [
            "random",
            "corr",
            "all",
            "target",
            "reconstruct",
            "singletons",
            "rotate",
            "rotate_cached",
            "every_peer",
            "clock",
            "state",
        ]
    }
    clock = 4 * (np.arange(len(y)) % config[2]) // config[2]
    # The two leading feature blocks are the stale t-3 and t-4 observations.
    speed = np.mean(np.abs(x[:, :n] - x[:, n : 2 * n]), axis=1)
    state = clock * 2 + (speed > np.median(speed[train]))
    selectors = [
        (key, ids, regime_choices(model, train, ids, penalty))
        for key, ids in [("clock", clock), ("state", state)]
    ]
    for group in groups:
        pool = np.setdiff1d(sensors, group)
        # Optimize both objectives with identical conditioning on the stale data.
        feeds = greedy(c, b, pool, k)
        ranked = greedy(c, b[:, group], pool, 2 * k)
        chosen = ranked[:k]
        corr = ranked_correlation(z[train], y[train][:, group], pool, k)
        # All choices use the same later forecasting model. Replace just the
        # selection criterion by reconstruction of recipients' t-1 readings.
        now = c[:, 1::2] - penalty * np.eye(len(c))[:, 1::2]
        reconstruction = greedy(c, now[:, group], pool, k)
        # Rank the one-at-a-time conditional gains without updating them.
        blocks = np.column_stack((2 * pool, 2 * pool + 1))
        co = c[blocks[:, :, None], blocks[:, None, :]]
        rhs = b[:, group][blocks]
        single = (rhs * np.linalg.solve(co, rhs)).sum((1, 2))
        top = pool[np.argsort(-single)[:k]]
        for key, sel in [
            ("corr", corr),
            ("all", feeds),
            ("target", chosen),
            ("every_peer", pool),
            ("reconstruct", reconstruction),
            ("singletons", top),
        ]:
            pred[key][:, group] = error_on(model, rows, group, sel, sel) ** 2
        for _ in range(32):
            sel = rng.choice(pool, k, replace=False)
            pred["random"][:, group] += error_on(model, rows, group, sel, sel) ** 2 / 32
        # Interleave the top 2K; compare the exact same schedule with and without memory.
        first, second = ranked[::2], ranked[1::2]
        for offset, sel in enumerate((first, second)):
            pred["rotate"][offset::2, group] = (
                error_on(model, rows[offset::2], group, sel, sel) ** 2
            )
        pred["rotate_cached"][:, group] = forecast_schedule(model, rows, group, first, second) ** 2
        for key, ids, choices in selectors:
            pred[key][:, group] = conditional_errors(model, rows, group, pool, k, ids, choices) ** 2
        np.testing.assert_allclose(
            error_on(model, rows, group, chosen, chosen),
            errors(model, hold, chosen)[:, group],
            atol=1e-10,
        )
    base = r[hold] ** 2
    week = np.arange(len(rows)) // (7 * config[2])
    count = week[-1] + 1
    w = rng.multinomial(count, np.ones(count) / count, size=1999)

    def overall(a):
        return w @ np.bincount(week, weights=a.mean(axis=1))

    print("MSE reductions vs stale by method (%)")
    for key, e in pred.items():
        print(f"{key:14s} {100 * (1 - e.mean() / base.mean()):7.2f}")
    for new, old in [
        ("target", "all"),
        ("target", "random"),
        ("target", "corr"),
        ("target", "reconstruct"),
        ("target", "singletons"),
        ("rotate_cached", "target"),
        ("rotate_cached", "rotate"),
        ("clock", "target"),
        ("state", "target"),
        ("state", "clock"),
    ]:
        e, ref = pred[new], pred[old]
        low, high = np.percentile(100 * (1 - overall(e) / overall(ref)), [2.5, 97.5])
        print(
            f"{new} vs {old}, MSE reduction {100 * (1 - e.mean() / ref.mean()):.2f}% [{low:.2f},{high:.2f}], "
            f"wins {np.sum(e.mean(0) < ref.mean(0))}/{n}",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--seed", type=int, default=20261225)
    cli.add_argument("--panels", nargs="+", choices=list(PANELS), default=list(PANELS))
    args = cli.parse_args()
    for name in args.panels:
        compare(name, args)
