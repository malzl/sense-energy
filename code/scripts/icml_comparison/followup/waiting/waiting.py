"""Chronological forecasts of next-day volume, calibrated and evaluated on successive dates."""

import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "results/experiments/icml_comparison"
OUT = BASE / "followup/waiting"
TIMES = np.arange(16)
QUANTILES = np.arange(1, 10) / 10
FEES = (0.0, 0.005, 0.01, 0.02, 0.05, 0.10)
WEIGHTS = np.array([0.15] + [0.1] * 7 + [0.15])
COEFF = 2 * WEIGHTS.cumsum() - 1 - WEIGHTS


def prepare(src):
    z = np.load(BASE / "overlap" / f"{src}.npz")
    first = z["day"].min()
    # Leave an unscored day between the last target of each period and first
    # issue of the next. Target day d starts 15 half hours after the early forecast.
    cal = first - 182
    policy = first - 91
    x = z["x"]
    scale = np.nanmean(x[:, : (cal - 1) * 48].astype(float), 1)
    assert np.all(np.isfinite(scale)) and (scale > 0).all()
    n = x.shape[1] // 48
    d, j = np.where(np.ones((n, len(x)), bool))
    admissible = (d >= 8) & ~np.isin(d, [cal - 1, policy - 1, first - 1])
    d, j = d[admissible], j[admissible]
    pointer = d[:, None] * 48 + np.arange(-351, 48)
    windows = x[j[:, None], pointer]
    good = np.isfinite(windows).all(1)
    d, j, windows = d[good], j[good], windows[good]
    group = z["g"][j]
    daytype = z["dow"][d]
    doy = z["doy"][d]
    hist = 100 * windows[:, :351] / scale[j, None]
    target = 100 * windows[:, 351:].mean(1, dtype=float) / scale[j]
    idx = np.searchsorted([cal, policy, first], d, side="right")
    for k in range(3):
        assert d[idx == k].max() * 48 + 47 < d[idx == k + 1].min() * 48 - 15
    with np.load(BASE / "recall" / f"future_{src}_tiny_718_issue_random_future.npz") as f:
        for values, name in [(d, "future_day"), (j, "future_j"), (group, "future_group")]:
            np.testing.assert_array_equal(values[idx == 3], f[name])
    data = dict(
        data=src,
        series=len(set(j[idx == 3])),
        groups=len(set(group[idx == 3])),
        calendar_days=n - first,
        potential=(n - first) * len(x),
        source_eligible=len(z["day"]),
        train=sum(idx == 0),
        calibration=sum(idx == 1),
        policy=sum(idx == 2),
        test=sum(idx == 3),
    )
    return hist, target, j, group, d, daytype, doy, idx, data


def features(history, t, dow, doy):
    # The caller slices at the issue time. history ends just before the decision.
    assert history.shape[1] == 336 + t
    m = history.mean(1)
    std = history.std(1)
    change = history[:, -1] - history[:, -49]
    trend = history[:, -6:].mean(1) - history[:, -12:-6].mean(1)
    yesterday = history[:, -24:].mean(1) - history[:, -72:-48].mean(1)
    weekly = history[:, 15:63].mean(1)
    feats = [
        dow,
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.full(len(history), t),
        m,
        std,
        weekly,
        weekly - m,
        history[:, -1],
        change,
        trend,
        yesterday,
    ]
    # Compare only the observed part of the current day to earlier days.
    for days in (1, 2, 7):
        lag = days * 48
        if days == 7:
            # At 16:30 only seven full days of lookback are available.
            feats.append(history[:, -lag:].mean(1))
        else:
            feats.append(
                history[:, 351 - lag : 351 - lag + 24].mean(1)
                if days > 1
                else history[:, 303:].mean(1)
            )
    for k in (3, 12, 24, 48, 96):
        a = history[:, -k:]
        feats.extend([a.mean(1), a.std(1), a.mean(1) - history[:, -k - 48 : -48].mean(1)])
    return np.column_stack(feats).astype("f")


def predict(hist, target, dow, doy, idx):
    # One direct volume model for all issue times, one model per panel.
    train = idx == 0
    values = np.concatenate(
        [features(hist[train, : 336 + t], t, dow[train], doy[train]) for t in TIMES]
    )
    learner = lgb.LGBMRegressor(
        n_estimators=140,
        num_leaves=31,
        learning_rate=0.07,
        objective="regression_l1",
        min_child_samples=80,
        random_state=738,
        n_jobs=2,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    learner.fit(values, np.tile(target[train], len(TIMES)))
    del values
    z = ~train
    estimates = []
    states = []
    for t in TIMES:
        x = features(hist[z, : 336 + t], t, dow[z], doy[z])
        raw = learner.booster_.predict(x, num_threads=2)
        mask = idx[z] == 1
        calibration = np.quantile(target[z][mask] - raw[mask], QUANTILES)
        pred = raw[:, None] + calibration
        estimates.append(pred)
        info = x[:, [0, 1, 2, 4, 5, 6, 9, 10, 11, 18, 19, 20, 24, 25, 26]].astype(float)
        states.append(np.column_stack([info, abs(info[:, 6:]), pred[:, 4]]))
    return np.stack(estimates, axis=1), np.stack(states, axis=1)


def weights(g, d, v, block=14):
    _, g = np.unique(g, return_inverse=True)
    b = (d - d.min()) // block
    n, m = g.max() + 1, b.max() + 1
    total = np.zeros((n, m, v.shape[1] + 1))
    np.add.at(total, (g, b), np.column_stack([v, np.ones(len(v))]))
    rng = np.random.default_rng(744103)
    u, w = rng.exponential(size=(3999, n)), rng.exponential(size=(3999, m))
    out = np.einsum("ij,ik,jkl->il", u, w, total, optimize=True)
    return out[:, :-1] / out[:, -1:]


def decide(state, cost, policy, test):
    # At t estimate today's cost minus the cost of continuing and using
    # the fitted downstream stopping policy, conditional on current information.
    # Training labels are only used in policy dates. Later actions see only their own inputs.
    n = len(cost)
    stop = np.full(n, 15)
    for t in reversed(TIMES[:-1]):
        h = state[:, t]
        x = (h - h[policy].mean(0)) / h[policy].std(0).clip(min=1e-5)
        x = np.column_stack([np.ones(n), np.clip(x, -5, 5)])
        features_train = x[policy]
        advantage = cost[policy, t] - cost[policy, stop[policy]]
        penalty = np.eye(x.shape[1]) * (len(features_train) * 0.20)
        penalty[0, 0] = 0
        coef = np.linalg.solve(
            features_train.T @ features_train + penalty, features_train.T @ advantage
        )
        stop[x @ coef <= 0] = t
    return stop[test]


def intervals(samples, point):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return np.round([point, lo, hi], 8).tolist()


def analyse(src):
    hist, target, j, g, d, dow, doy, idx, sample = prepare(src)
    print(sample, flush=True)
    forecast, state = predict(hist, target, dow, doy, idx)
    pre = idx > 0
    groups, days, obs, idx = g[pre], d[pre], target[pre], idx[pre]
    policy, test = idx == 2, idx == 3
    loss = np.abs(forecast[:, :, 4] - obs[:, None])
    crps = ((abs(forecast - obs[:, None, None]) - forecast * COEFF) * WEIGHTS).sum(-1)
    coverage = (obs[:, None] >= forecast[:, :, 0]) & (obs[:, None] <= forecast[:, :, -1])
    values = np.column_stack([loss[test], crps[test]])
    boot = weights(groups[test], days[test], values)
    volume, score = np.split(values.mean(0), 2)
    rows = []
    for t in TIMES:
        clock = 33 + t
        reduction = intervals(
            100 * (1 - boot[:, t] / boot[:, 0]), 100 * (1 - volume[t] / volume[0])
        )
        r = intervals(100 * (1 - boot[:, t + 16] / boot[:, 16]), 100 * (1 - score[t] / score[0]))
        fee = intervals(boot[:, 0] - boot[:, t], volume[0] - volume[t])
        rows.append(
            dict(
                data=src,
                time=f"{clock // 2:02d}:{(clock % 2) * 30:02d}",
                hours=t / 2,
                crps=score[t],
                crps_gain=r[0],
                crps_lo=r[1],
                crps_hi=r[2],
                absolute=volume[t],
                loss_gain=reduction[0],
                loss_lo=reduction[1],
                loss_hi=reduction[2],
                break_even=fee[0],
                break_lo=fee[1],
                break_hi=fee[2],
                coverage=coverage[test, t].mean(),
            )
        )
    decisions = []
    for price in FEES:
        cost = loss + price * TIMES / 2
        fixed = cost[policy].mean(0).argmin()
        stop = decide(state, cost, policy, test)
        c = cost[test]
        static = c[:, fixed]
        learned = c[np.arange(len(stop)), stop]
        base = np.column_stack([static, learned, c[:, 0], c[:, -1]])
        stats = dict(
            data=src,
            per_hour=price,
            fixed_delay=fixed / 2,
            mean_delay=stop.mean() / 2,
            early_share=(stop == 0).mean(),
            last_share=(stop == 15).mean(),
            fixed_cost=static.mean(),
            learned_cost=learned.mean(),
            early_cost=c[:, 0].mean(),
            late_cost=c[:, -1].mean(),
        )
        for block in (14, 28):
            v = weights(groups[test], days[test], base, block)
            for k, name in [(0, "fixed"), (2, "early"), (3, "late")]:
                pct = intervals(
                    100 * (1 - v[:, 1] / v[:, k]), 100 * (1 - learned.mean() / base[:, k].mean())
                )
                stats[name + "_gain"], stats[f"{name}_lo{block}"], stats[f"{name}_hi{block}"] = pct
        decisions.append(stats)
    return sample, rows, decisions


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.nice(0) >= 10
    OUT.mkdir(exist_ok=True, parents=True)
    samples, curves, actions = [], [], []
    for name in ("sense", "uci"):
        sample, rows, decisions = analyse(name)
        samples.append(sample)
        curves.extend(rows)
        actions.extend(decisions)
    for filename, records in [("sample", samples), ("volumes", curves), ("decisions", actions)]:
        pd.DataFrame(records).to_csv(OUT / f"{filename}.csv", index=False)
