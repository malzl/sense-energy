"""Intraday posterior from Gaussian smoothing of the empirical trajectories.
Each component shares a shrunken covariance. The mixture preserves the empirical
mean and diagonal variance up to a numerical floor before conditioning.
"""

from common import *
import os
from scipy.special import ndtri, ndtr, softmax
import numba

CACHE = Path(os.environ["RUN_CACHE"])


@numba.njit
def inverse(weights, mus, sds, levels):
    frommath = 0.7071067811865475
    n, m, d = mus.shape
    out = np.empty((n, d, len(levels)))
    for i in range(n):
        for j in range(d):
            lo = mus[i, :, j].min() - 5 * sds[i, j]
            mx = mus[i, :, j].max() + 5 * sds[i, j]
            for k, tau in enumerate(levels):
                hi = mx
                for _ in range(18):
                    mid = (lo + hi) * 0.5
                    val = 0.0
                    for a in range(m):
                        arg = (mid - mus[i, a, j]) * frommath / sds[i, j]
                        val += weights[i, a] * (1.0 + math.erf(arg)) * 0.5
                    if val >= tau:
                        hi = mid
                    else:
                        lo = mid
                out[i, j, k] = (lo + hi) * 0.5
    return out


import math


def posterior(h, y, o, rho, gamma, latent):
    freq = y.shape[-1] // 24
    end = o * freq
    cols = np.r_[np.arange(end - 4 * freq, end), end + freq * np.array(LEADS) - 1]
    obs = y[:, cols[:-3]]
    hist = h[:, :, cols]
    n, m, d = hist.shape
    if latent:
        order = hist.argsort(axis=1, kind="stable").argsort(axis=1)
        sim = ndtri((order + 0.5) / m)
        x = obs[:, None, :]
        obs = ndtri(
            ((hist[:, :, :-3] < x).sum(1) + 0.5 * (hist[:, :, :-3] == x).sum(1) + 0.5) / (m + 1)
        )
    else:
        sim = hist
    center = sim.mean(1)
    dlt = sim - center[:, None, :]
    cov = dlt.transpose(0, 2, 1) @ dlt / m
    L = cov[:, :-3, :-3] * (1 - gamma)
    diag = np.arange(d - 3)
    L[:, diag, diag] += gamma * cov[:, diag, diag] + 1.0e-7
    prior = np.diagonal(cov[:, -3:, -3:], axis1=1, axis2=2) + 1.0e-7
    cross = (1 - gamma) * cov[:, :-3, -3:]
    gain = np.linalg.solve(L, cross)
    sd = np.sqrt(np.maximum(rho * (prior - np.sum(cross * gain, axis=1)), 1.0e-10))
    if rho == 1.0:
        # Single Gaussian, also used in latent rank coordinates
        mu = center[:, -3:] + np.einsum("ij,ijk->ik", obs - center[:, :-3], gain)
        q = mu[:, :, None] + sd[:, :, None] * ndtri(TAU)
    else:
        loc = center[:, None, :] + np.sqrt(1.0 - rho) * dlt
        r = obs[:, None, :] - loc[:, :, :-3]
        mu = loc[:, :, -3:] + r @ gain
        weights = softmax(
            -0.5 / rho * np.einsum("ijk,ikj->ij", r, np.linalg.solve(L, r.transpose(0, 2, 1))),
            axis=1,
        )
        q = inverse(weights, mu, sd, TAU)
    if latent:
        ranked = np.sort(hist[:, :, -3:], axis=1).transpose(0, 2, 1)
        loc = np.clip(ndtr(q) * m - 0.5, 0, m - 1)
        a = loc.astype(int)
        q = np.take_along_axis(ranked, a, axis=2) * (1.0 - (loc - a)) + np.take_along_axis(
            ranked, np.minimum(m - 1, a + 1), axis=2
        ) * (loc - a)
    return np.maximum(0.0, q)


def predict(h, y, rho, gamma, latent):
    return np.vstack(
        [
            np.concatenate(
                [posterior(h[i : i + 768], y[i : i + 768], o, rho, gamma, latent) for o in ORIGINS],
                1,
            )
            for i in range(0, len(y), 768)
        ]
    )


def truth(y):
    f = y.shape[1] // 24
    return np.column_stack([y[:, (o + h) * f - 1] for o in ORIGINS for h in LEADS])


def run(task):
    meta, tr, va, elig = trainidx(task)
    _, y, h = profiles(task, "train")
    obs, hist = y[va], h[va]
    m = weights(meta.iloc[va])
    vals = []
    for name, rho, latent in (
        ("normal", 1.0, False),
        ("copula", 1.0, True),
        ("mixture", 0.35, False),
        ("mixture", 0.75, False),
    ):
        for gamma in (0.05, 0.3, 0.7):
            q = predict(hist, obs, rho, gamma, latent)
            loss = (score(q, truth(obs))["crps"] * m).mean()
            vals.append(
                dict(task=task, method=name, rho=rho, gamma=gamma, latent=latent, validation=loss)
            )
            print(name, rho, gamma, loss, flush=True)
    table = pd.DataFrame(vals).sort_values("validation")
    table.to_csv(ROOT / "fits" / f"{task}_conditioning.csv", index=False)
    _, y, h = profiles(task, "test")
    for r in table.drop_duplicates("method").itertuples():
        p = predict(h, y, r.rho, r.gamma, r.latent)
        np.save(CACHE / f"{task}_{r.method}.npy", p.astype("float32"))
        print(task, r.method, score(p, truth(y))["crps"].mean(), flush=True)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        run(task)
