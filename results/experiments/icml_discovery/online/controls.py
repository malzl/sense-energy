"""Chronological controls for a battery with 0.4 mean-power hours and a 20% limit."""

import os
import sys
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="1",
    NUMBA_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)
import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "icml_spans"
sys.path.insert(0, str(BASE / "routes/dispatch"))
Q = 0.025
P = 0.20
B = 0.8
T = 48


def inputs(domain):
    assert domain in ("nhs", "electricity", "redset")
    root = BASE / "local" / domain
    train, test = [pd.read_csv(root / k / "index.csv") for k in ("train", "test")]
    dates = np.unique(train.day)
    cutoff = dates[4 * len(dates) // 5]
    eligible = train.day.to_numpy() <= test.day.min() + (365 if domain == "nhs" else 0) - 2
    tr = np.flatnonzero(train.day.to_numpy() < cutoff - 1)
    val = np.flatnonzero(eligible & (train.day.to_numpy() >= cutoff))
    refit = np.flatnonzero(eligible)
    old = pd.read_csv(BASE / "summaries" / f"validation_choice_{domain}.csv").iloc[0]
    assert (len(tr), len(val), len(refit)) == (old.training, old.validation, old.refit)
    assert train.day.iloc[tr].max() <= train.day.iloc[val].min() - 2

    def load(s, ix):
        m = train.iloc[ix] if s == "train" else test
        paths, y = [np.load(root / s / (key + ".npy"), mmap_mode="r")[ix] for key in ("daily", "y")]
        assert paths.shape == (len(m), 28, T) and y.shape == (len(m), T)
        assert (
            np.isfinite(paths).all()
            and (paths >= 0).all()
            and np.isfinite(y).all()
            and (y >= 0).all()
        )
        return m.reset_index(drop=True), np.ascontiguousarray(paths), np.ascontiguousarray(y)

    return (
        lambda: load("train", tr),
        lambda: load("train", val),
        lambda: load("train", refit),
        lambda: load("test", slice(None)),
    )


def equal(m, a):
    return float(pd.Series(a).groupby(m.j.to_numpy()).mean().mean())


@njit
def action_curve(profile, t, prior, budget, shift, rho):
    """Minimum final peak for each current action if the realised suffix were known.

    profile is one member of the forecast ensemble at prediction time. The
    current action uses up energy even if it exceeds the concurrent demand.
    The sort computes the exact hindsight floor for a future suffix; it is
    never called with an observed test suffix in any deployable controller.
    """
    now = max(0.0, profile[t] + shift)
    levels = np.empty(T)
    m = 0
    for j in range(t + 1, T):
        shift *= rho
        z = max(0.0, profile[j] + shift)
        i = m
        while i > 0 and levels[i - 1] < z:
            levels[i] = levels[i - 1]
            i -= 1
        levels[i] = z
        m += 1
    # Increase the energy reserved for future periods. The number of
    # readings touching the water level only increases.
    costs = np.empty(9)
    use = min(8, budget)
    if m:
        width = 1
        run = levels[0]
        prior = max(prior, levels[0] - P)
    for act in range(use, -1, -1):
        peak = max(prior, now - Q * act)
        if m:
            left = (budget - act) * Q
            floor = (run - left) / width
            while width < m and levels[width] > floor:
                run += levels[width]
                width += 1
                floor = (run - left) / width
            peak = max(peak, floor)
        costs[act] = peak
    return costs


@njit
def recede(paths, centres, truth, alpha, rho, penalty, always=False):
    """Replan at each slot using previous observations and the remaining budget."""
    commands = np.zeros(truth.shape)
    for j in range(len(truth)):
        peak = 0.0
        tank = 32
        for t in range(T):
            if tank == 0:
                break
            change = alpha * (truth[j, t - 1] - centres[j, t - 1]) if t > 0 else 0.0
            cost = np.zeros(9)
            bound = min(8, tank)
            for path in paths[j]:
                c = action_curve(path, t, peak if not always else 0.0, tank, change, rho)
                for k in range(bound + 1):
                    cost[k] += c[k]
            best = 0
            minimum = cost[0]
            for k in range(1, bound + 1):
                val = cost[k] + len(paths[j]) * k * Q * penalty
                if val < minimum - 1e-10:
                    minimum = val
                    best = k
            commands[j, t] = best * Q
            tank -= best
            peak = max(peak, truth[j, t] - commands[j, t])
    return commands


def performance(y, actions):
    assert actions.shape == y.shape
    assert (actions >= 0.0).all() and actions.max() <= P + 1e-9 and actions.sum(1).max() <= B + 1e-9
    return 100 * (y.max(1) - np.maximum(y - actions, 0.0).max(1))


def forecast_controls(m, paths, y, tuning=None):
    rows = []
    outcomes = {}
    mu = paths.mean(1)
    for name in ("fixed_plan", "mean_recede", "path_recede", "update_mean", "update_paths"):
        pool = mu[:, None, :] if name in ("fixed_plan", "mean_recede", "update_mean") else paths
        grid = [(0.0, 0.0)]
        if name.startswith("update"):
            grid = [(a, r) for a in (0.5, 1.0) for r in (0.0, 0.75, 0.98)]
        options = [(a, r, 0.0) for a, r in grid]
        if tuning is not None:
            cfg = tuning[tuning.name == name].iloc[0]
            options = [(float(cfg.alpha), float(cfg.rho), float(cfg.penalty))]
        for a, r, p in options:
            actions = recede(pool, mu, y, a, r, p, name == "fixed_plan")
            reward = performance(y, actions)
            rows.append(
                dict(
                    name=name,
                    alpha=a,
                    rho=r,
                    penalty=p,
                    mean=equal(m, reward),
                    cases=len(m),
                    series=m.j.nunique(),
                )
            )
            outcomes[name] = reward
        print(name, round(max(row["mean"] for row in rows if row["name"] == name), 4), flush=True)
    return pd.DataFrame(rows), outcomes


def check():
    rng = np.random.default_rng(413)
    for _ in range(50):
        profile = rng.uniform(0.0, 1.4, T)
        t = int(rng.integers(T))
        prior = rng.random()
        left = int(rng.integers(1, 33))
        got = action_curve(profile, t, prior, left, 0.0, 0.0)
        for k in range(min(left, 8) + 1):
            z = np.sort(profile[t + 1 :])[::-1]
            future = max(
                0.0,
                z.max(initial=0.0) - P,
                np.max((z.cumsum() - (left - k) * Q) / np.arange(1, len(z) + 1), initial=0.0),
            )
            np.testing.assert_allclose(
                got[k], max(prior, profile[t] - k * Q, future), atol=1e-10, rtol=0.0
            )


if __name__ == "__main__":
    check()
    name = sys.argv[1]
    _, val, _, _ = inputs(name)
    table, _ = forecast_controls(*val())
    table["chosen"] = False
    table.loc[table.groupby("name")["mean"].idxmax(), "chosen"] = True
    table.to_csv(HERE / f"controls_validation_{name}.csv", index=False, mode="x")
