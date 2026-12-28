"""Do clusters of NHS sites exist? Observed structure against data without clusters.

Null: a Gaussian copula with the same margins (zeros and indicators included), the same correlations between and
within trusts and the same trust sizes. It holds everything except groups. For each population and year: principal
components (number from column permutations), then
  k-means, K = 2-8        silhouette; prediction strength on halves of the trusts; adjusted Rand index (ARI) of
                          refits on resampled trusts
  Gaussian mixture        gain in BIC over one component
  Ward, HDBSCAN           agreement with k-means; number of dense groups and share of sites inside them
Writes clusters/existence.csv and clusters/existence_null.csv (aggregates).
"""

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matrix import OUT, YEARS, sites, standard
from scipy.stats import norm
from sklearn.cluster import HDBSCAN, KMeans, ward_tree  # noqa: F401
from sklearn.cluster import AgglomerativeClustering as Agg
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")
KS = range(2, 9)
NULLS, BOOT, SPLITS = 100, 10, 20
POPULATIONS = {
    "all clinical sites": None,
    "acute": [0],
    "other inpatient": [1],
    "other clinical": [2],
}


def components(Z, k):
    m = Z.mean(0)
    _, s, v = np.linalg.svd(Z - m, full_matrices=False)
    return (Z - m) @ v[:k].T, (m, v[:k])


def number(Z, rng, reps=20):
    """Components whose variance exceeds the 95th percentile after permuting every column."""
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
    q = [
        np.linalg.svd(
            np.stack([rng.permutation(c) for c in (Z - Z.mean(0)).T], 1), compute_uv=False
        )
        for _ in range(reps)
    ]
    return int(np.clip(np.argmin(s > np.percentile(q, 95, 0)), 2, 10))


def km(P, k, seed=0, n=5):
    return KMeans(k, n_init=n, random_state=seed).fit(P)


def moments(U, g):
    """Between and within covariance of scores by trust (method of moments)."""
    t, i = np.unique(g, return_inverse=True)
    n = np.bincount(i)
    M = np.stack([np.bincount(i, U[:, j]) for j in range(U.shape[1])], 1) / n[:, None]
    R = U - M[i]
    W = R.T @ R / (len(U) - len(t))
    m = U.mean(0)
    B = ((M - m) * n[:, None]).T @ (M - m) / (len(t) - 1)
    n0 = (len(U) - (n**2).sum() / len(U)) / (len(t) - 1)
    return (B - W) / n0, W


def psd(C, least=1e-4):
    w, v = np.linalg.eigh((C + C.T) / 2)
    return (v * np.clip(w, least, None)) @ v.T


def copula(Z, g, rng, steps=12):
    """Fit latent between- and within-trust covariances so that simulated data repeat those of Z."""
    single = len(np.unique(g)) == len(Z)  # one row per trust: a single level
    B0, W0 = (np.zeros((Z.shape[1],) * 2), np.cov(Z.T)) if single else moments(Z, g)
    sorted_, n = np.sort(Z, 0), len(Z)
    B, W = (B0, psd(W0)) if single else (psd(B0), psd(W0))
    t, i = np.unique(g, return_inverse=True)

    def draw(B, W, rng):
        s = np.sqrt(np.diag(B) + np.diag(W))
        U = rng.multivariate_normal(np.zeros(len(B)), B, len(t), method="eigh")[i]
        U = (U + rng.multivariate_normal(np.zeros(len(B)), W, n, method="eigh")) / s
        rank = np.clip((norm.cdf(U) * n).astype(int), 0, n - 1)
        return np.take_along_axis(sorted_, rank, 0)

    for _ in range(steps):
        if single:
            W = psd(W + 0.7 * (W0 - np.mean([np.cov(draw(B, W, rng).T) for _ in range(8)], 0)))
            continue
        sim = [moments(draw(B, W, rng), g) for _ in range(8)]
        Bs, Ws = (np.mean([s[j] for s in sim], 0) for j in (0, 1))
        B, W = psd(B + 0.7 * (B0 - Bs)), psd(W + 0.7 * (W0 - Ws))
    sim = [np.corrcoef(draw(B, W, rng).T) for _ in range(8)]
    error = np.abs(np.mean(sim, 0) - np.corrcoef(Z.T)).mean()
    return lambda rng: draw(B, W, rng), error


def strength(Z, g, k, d, rng):
    """Tibshirani and Walther: groups learned in half of the trusts must hold together in the other half."""
    out = []
    t = np.unique(g)
    for s in range(SPLITS):
        a = np.isin(g, rng.permutation(t)[: len(t) // 2])
        if min(a.sum(), (~a).sum()) < 5 * k:
            continue
        P, (m, v) = components(Z[a], d)
        Q = (Z[~a] - m) @ v.T
        other = km(P, k, s, 3).predict(Q)
        own = km(Q, k, s, 3).labels_
        low = 1.0
        for c in range(k):
            u = other[own == c]
            if len(u) > 1:
                n = np.bincount(u, minlength=k)
                low = min(low, (n * (n - 1)).sum() / (len(u) * (len(u) - 1)))
        out.append(low)
    return np.mean(out)


def refits(Z, g, k, d, ref, rng, reps):
    out = []
    t = np.unique(g)
    where = {u: np.flatnonzero(g == u) for u in t}
    for s in range(reps):
        ix = np.concatenate([where[u] for u in rng.choice(t, len(t))])
        P, (m, v) = components(Z[ix], d)
        out.append(ari(ref, km(P, k, s, 3).predict((Z - m) @ v.T)))
    return np.array(out)


def measure(Z, g, d, seed, reps=BOOT, labels=False):
    rng = np.random.default_rng(seed)
    P, _ = components(Z, d)
    row, lab = {}, {}
    bic = [
        GaussianMixture(k, covariance_type="full", reg_covar=1e-2, n_init=1, random_state=seed)
        .fit(P)
        .bic(P)
        for k in range(1, 7)
    ]
    row["mixture components"] = 1 + int(np.argmin(bic))
    row["mixture gain per site"] = (bic[0] - min(bic)) / len(Z)
    h = HDBSCAN(min_cluster_size=max(15, len(Z) // 40), min_samples=10, copy=True).fit(P).labels_
    row["dense groups"], row["share in dense groups"] = h.max() + 1, (h >= 0).mean()
    for k in KS:
        a = km(P, k, seed)
        row[f"silhouette {k}"] = silhouette_score(P, a.labels_)
        row[f"strength {k}"] = strength(Z, g, k, d, rng)
        row[f"refit {k}"] = refits(Z, g, k, d, a.labels_, rng, reps).mean()
        lab[k] = a.labels_
    return (row, lab, h) if labels else row


def main(only=None):
    rows, nulls = [], []
    for year in YEARS:
        for name, groups in POPULATIONS.items():
            if only and name not in only:
                continue
            d, X = sites(year, groups=groups)
            Z, gap = standard(X)
            g = pd.factorize(d.trust)[0]
            rng = np.random.default_rng(1)
            q = number(Z, rng)
            row, lab, h = measure(Z, g, q, 0, 30, True)
            P, _ = components(Z, q)
            draw, error = copula(Z, g, rng)
            null = pd.DataFrame(
                Parallel(3)(
                    delayed(measure)(draw(np.random.default_rng(100 + s)), g, q, s)
                    for s in range(NULLS)
                )
            )
            info = dict(
                year=year, population=name, sites=len(d), trusts=len(set(g)), variables=X.shape[1]
            )
            info |= dict(filled_pct=100 * gap, components=q, correlation_error=error)
            for m, v in row.items():
                n = null[m]
                rows.append(
                    info
                    | dict(
                        measure=m,
                        observed=v,
                        null_mean=n.mean(),
                        null_lo=n.quantile(0.025),
                        null_hi=n.quantile(0.975),
                        p=(1 + (n >= v - 1e-9).sum()) / (1 + len(n)),
                    )
                )
            for k in KS:
                w = Agg(k).fit(P).labels_
                m = GaussianMixture(k, reg_covar=1e-2, n_init=3, random_state=0).fit(P).predict(P)
                for label, v in (("ward", w), ("mixture", m)):
                    rows.append(
                        info | dict(measure=f"ARI k-means and {label} {k}", observed=ari(lab[k], v))
                    )
                rows.append(
                    info
                    | dict(measure=f"ARI k-means and site type {k}", observed=ari(lab[k], d.type))
                )
                rows.append(
                    info | dict(measure=f"ARI k-means and group {k}", observed=ari(lab[k], d.group))
                )
            nulls.append(null.assign(year=year, population=name))
            t = pd.DataFrame(rows)
            print(
                year,
                name,
                len(d),
                "sites",
                X.shape[1],
                "variables",
                q,
                "components, filled",
                round(100 * gap, 1),
                "%, error",
                round(error, 3),
                flush=True,
            )
            print(
                t[(t.year == year) & (t.population == name)][
                    ["measure", "observed", "null_mean", "null_lo", "null_hi", "p"]
                ]
                .round(3)
                .to_string(index=False),
                flush=True,
            )
            tag = "" if not only else "_" + str(list(POPULATIONS).index(only[0]))
            t.to_csv(OUT / f"existence{tag}.csv", index=False, float_format="%.5g")
            pd.concat(nulls).to_csv(
                OUT / f"existence_null{tag}.csv", index=False, float_format="%.5g"
            )


if __name__ == "__main__":
    main(sys.argv[1:] or None)
