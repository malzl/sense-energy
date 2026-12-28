"""Learn the marginal value of each quantum now under an optimistic continuation."""

import sys
import time

from controls import HERE, Q, T, action_curve, equal, inputs, njit, np, pd, performance

# isort: split
import lightgbm as lgb


def shift(a, k, first=0.0):
    b = np.empty_like(a)
    b[:, :k] = first
    b[:, k:] = a[:, :-k]
    return b


def features(m, paths, y, condition, lag=1):
    f = paths.mean(1)
    w = paths.std(1)
    ranged = np.maximum.accumulate(paths[:, :, ::-1], axis=2)[:, :, ::-1].copy()
    tail = ranged.mean(1)
    spread = ranged.std(1)
    future = np.maximum.accumulate(f[:, ::-1], axis=1)[:, ::-1]
    near = np.mean(paths >= ranged - 0.10, axis=1)
    atmax = (paths == ranged).mean(1)
    del ranged
    head = f.max(1, keepdims=True)
    loc = np.arange(T)[None, :]
    week = m.week.to_numpy()[:, None]
    nxt = np.roll(f, -1, axis=1)
    nxt[:, -1] = 0.0
    signals = [
        loc,
        week,
        week >= 5,
        f,
        w,
        f - head,
        f - tail,
        f - future,
        tail,
        spread,
        near,
        atmax,
        f - shift(f, 1),
        nxt - f,
        head,
        f.mean(1, keepdims=True),
        w.mean(1, keepdims=True),
        (paths.max(2) - paths.mean(2)).mean(1, keepdims=True),
    ]
    if condition:
        # shift before every computation involving the observed series
        assert lag in (1, 2)
        prev = shift(y, lag)
        err = prev - shift(f, lag)
        momentum = prev - shift(prev, 1)
        errors = np.cumsum(err, axis=1)
        signals.extend(
            [
                prev,
                err,
                err / np.maximum(0.025, shift(w, lag)),
                momentum,
                err - shift(err, 1),
                prev - f,
                prev - tail,
                prev - future,
                prev - shift(prev, 2),
                prev - shift(prev, 4),
                errors / np.maximum(loc + 1 - lag, 1),
            ]
        )
        for k in (3, 8):
            signals.append(
                (errors - shift(errors, k)) / np.maximum(np.minimum(loc + 1 - lag, k), 1)
            )
    stack = np.empty((*f.shape, len(signals)), dtype=np.float32)
    for i, x in enumerate(signals):
        stack[:, :, i] = np.clip(x, -30.0, 30.0)
    return stack


@njit
def training_states(y, randoms):
    # Synthetic state and candidate depend only on observed prefix and random seed.
    previous = np.empty_like(y)
    tank = np.empty_like(y)
    action = np.empty_like(y)
    slope = np.empty_like(y)
    for i in range(len(y)):
        current = 0.0
        for t in range(T):
            rnd = randoms[i, t]
            b = 32 if t == 0 or rnd[0] < 0.25 else 32 - int(rnd[1] * min(32, 8 * t + 1))
            old = max(0.0, current - min(8, 32 - b) * Q * rnd[2])
            if rnd[3] < 0.25:
                old = 0.0
            a = int(rnd[4] * min(8, b))
            costs = action_curve(y[i], t, old, b, 0.0, 0.0)
            previous[i, t] = old
            tank[i, t] = b
            action[i, t] = a
            slope[i, t] = (costs[a] - costs[a + 1]) / Q
            current = max(current, y[i, t])
    return previous, tank, action, slope


def extra(x, old, b, a):
    # x[:,3] is the current ensemble mean, x[:,8] the mean remaining maximum
    return np.column_stack(
        [x, old, old - x[:, 3], old - x[:, 8], b, a, b - a, old + a * Q - x[:, 3]]
    ).astype("float32")


def fit(m, paths, y, condition):
    featureset = features(m, paths, y, condition)
    gen = np.random.default_rng(413)
    previous, tank, a, target = training_states(y, gen.random((*y.shape, 5)))
    frame = extra(
        featureset.reshape(-1, featureset.shape[-1]), previous.ravel(), tank.ravel(), a.ravel()
    )
    assert np.abs(target).max() < 1.00001
    params = dict(
        objective="regression",
        learning_rate=0.07,
        num_leaves=31,
        max_bin=100,
        min_data_in_leaf=max(40, len(m) // 80),
        lambda_l2=2.0,
        verbosity=-1,
        seed=413,
        num_threads=2,
        deterministic=True,
        force_col_wise=True,
    )
    return lgb.train(params, lgb.Dataset(frame, label=target.ravel()), num_boost_round=90)


def apply(model, x, y, penalty, carry):
    n = len(x)
    budget = np.full(n, 32)
    peak = np.zeros(n)
    commands = np.zeros_like(y)
    for t in range(T):
        ix = np.flatnonzero(budget > 0)
        if not len(ix):
            break
        row = np.repeat(x[ix, t], 8, axis=0)
        prior = np.repeat(peak[ix] * carry, 8)
        b = np.repeat(budget[ix], 8)
        actions = np.tile(np.arange(8), len(ix))
        gain = model.predict(extra(row, prior, b, actions), num_threads=2).reshape(-1, 8)
        total = np.cumsum(gain - penalty, axis=1)
        total[np.arange(8)[None, :] >= budget[ix, None]] = -np.inf
        pick = np.argmax(np.column_stack([np.zeros(len(ix)), total]), axis=1)
        commands[ix, t] = pick * Q
        budget[ix] -= pick
        peak = np.maximum(peak, y[:, t] - commands[:, t])
    return commands


def validate(domain):
    train, val, _, _ = inputs(domain)
    rows = []
    m, paths, y = train()
    mv, pv, yv = val()
    for condition in (True, False):
        start = time.monotonic()
        model = fit(m, paths, y, condition)
        xv = features(mv, pv, yv, condition)
        print(domain, condition, "fit seconds", round(time.monotonic() - start, 1), flush=True)
        for carry in (1.0, 0.0):
            for penalty in (0.0, 0.025):
                a = apply(model, xv, yv, penalty, carry)
                reward = performance(yv, a)
                row = dict(
                    condition=condition,
                    carry=carry,
                    penalty=penalty,
                    mean=equal(mv, reward),
                    cases=len(mv),
                )
                rows.append(row)
                print(domain, row, flush=True)
    table = pd.DataFrame(rows)
    table["chosen"] = False
    table.loc[table.groupby("condition")["mean"].idxmax(), "chosen"] = True
    table.to_csv(HERE / f"learn_validation_{domain}.csv", mode="x", index=False)


if __name__ == "__main__":
    validate(sys.argv[1])
