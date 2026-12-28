"""Direct seasonal regression refit on each forecast date using preceding outcomes only."""

from transfer import OUT, ft, np
from pairs import read
from transfer_estimates import weighted
import pandas as pd


def features(raw, days, pos):
    # All features available to the forecast issued at position pos.
    x = raw[:, :pos]
    week = x[:, 15:63]
    recent = np.column_stack(
        [x[:, -j:].mean(1) for j in (1, 2, 4, 8, 16, 24, 48, 96, 144, 240, 336)]
    )
    residuals = np.column_stack(
        [(x[:, pos - w : pos] - x[:, pos - w - 48 : pos - 48]).mean(1) for w in (1, 4, 16, 48)]
    )
    levels = np.column_stack([week[:, a : a + 8].mean(1) for a in range(0, 48, 8)])
    return np.column_stack(
        [np.ones(len(x)), np.eye(7)[days % 7], levels, recent, residuals, x[:, -4:]]
    )


def fit(raw, days, pos):
    fx = features(raw, days, pos)
    y = raw[:, 351:]
    # Use the previous 180 eligible days. Hold out yesterday even at midnight.
    end = np.searchsorted(days, days - 1, "left")
    assert np.all(days[np.maximum(0, end - 1)][end > 0] <= days[end > 0] - 2)
    start = (end - 180).clip(0)

    def sums(x):
        z = np.concatenate((np.zeros_like(x[:1]), np.cumsum(x, axis=0)))
        return z[end] - z[start]

    gram = sums(fx[:, :, None] * fx[:, None, :])
    cross = sums(fx[:, :, None] * y[:, None, :])
    n = (end - start).clip(1)
    # Ridge with predictors scaled by their own rolling dispersion.
    v = np.diagonal(gram, axis1=-2, axis2=-1) - gram[:, 0, :] ** 2 / n[:, None]
    penalty = 0.05 * np.maximum(v, 1.0e-5 * n[:, None])
    penalty[:, 0] = 1.0e-8
    idx = np.arange(len(penalty[0]))
    gram[:, idx, idx] += penalty
    beta = np.linalg.solve(gram, cross)
    pred = np.einsum("ni,nij->nj", fx, beta)
    fallback = end < 35
    pred[fallback] = raw[fallback, 15:63]
    return pred, end


def scores(src):
    dd = read(src)
    q, j, sc, g, day = ft.later(src)
    q = q.reshape(-1, 399)[: len(j)]
    s = np.empty((len(j), 3))
    count = []
    tau = np.arange(1, 10) / 10
    w = np.array([0.15] + [0.1] * 7 + [0.15])
    for h in np.unique(j):
        take = j == h
        x = dd["x"][h].astype(float)
        # Numerical rescaling fixed before the evaluation period, no future-dependent features.
        scale = dd["scale"][h]
        days = np.arange(8, len(x) // 48)
        rows = x[48 * days[:, None] + np.arange(-351, 48)]
        ok = np.isfinite(rows).all(1)
        days = days[ok]
        rows = rows[ok]
        at = np.searchsorted(days, day[take])
        np.testing.assert_array_equal(rows[at], q[take])
        rows /= scale
        for i, k in enumerate([336, 351, 0]):
            if k:
                pred, end = fit(rows, days, k)
            else:
                pred = rows[:, 15:63]
            error = rows[:, 351:] - pred
            assert np.all(end[at] >= 1)
            # Previous 84 eligible errors, from forecasts based on strictly earlier data.
            for e in np.unique(np.minimum(84, end[at])):
                mask = np.minimum(84, end[at]) == e
                inds = at[mask]
                past = end[inds, None] + np.arange(-e, 0)
                assert np.all(days[past] <= days[inds, None] - 2)
                qq = np.quantile(error[past], tau, axis=1).transpose(1, 2, 0) + pred[inds, :, None]
                y = rows[inds, 351:, None]
                crps = ((abs(y - qq) - qq * (2 * w.cumsum() - 1 - w)) * w).sum(2).mean(1)
                s[np.flatnonzero(take)[mask], i] = 100 * crps
        count.extend(end[at])
    assert np.isfinite(s).all()
    z = np.vstack([s.mean(0), weighted(g, day, s)])
    print(src, len(s), min(count), np.median(count), flush=True)
    records = []
    for label, v in [
        ("early", z[:, 0]),
        ("midnight", z[:, 1]),
        ("weekly", z[:, 2]),
        ("update", 100 * (1 - z[:, 1] / z[:, 0])),
    ]:
        records.append([src, label, v[0], *np.percentile(v[1:], [2.5, 97.5])])
    return records


if __name__ == "__main__":
    data = scores("sense") + scores("uci")
    df = pd.DataFrame(data, columns="source metric value lo hi".split())
    df.to_csv(OUT / "seasonal.csv", index=False)
    print(df)
