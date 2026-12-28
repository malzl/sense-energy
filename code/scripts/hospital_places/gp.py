"""Spatial mixed model by restricted maximum likelihood: universal kriging with a separate trust effect.

    y = X b + trust effect + spatial process + site noise (+ known measurement error)

Covariances: trust effect independent between trusts, spatial process exponential in distance (km), optionally with
geometric anisotropy. ``fit`` maximises the restricted likelihood with exact gradients; ``predict`` gives the mean and
the variance of a new observation, with the uncertainty of b. ``fit_binary`` is the same latent model for yes/no
outcomes (logit link, Laplace approximation, Rasmussen and Williams 2006, algorithms 3.1, 3.2 and 5.1).
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, roots_hermitenorm
from scipy.stats import norm

RANGE = (0.3, 300.0)  # km, e-folding distance


def distance(a, b, aniso=None):
    if aniso is not None:
        angle, ratio = aniso
        R = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle) * ratio, np.cos(angle) * ratio]]
        )
        a, b = a @ R.T, b @ R.T
    return np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2).sum(-1), 0))


def parts(names, theta, H, same):
    """Covariance and its derivatives with respect to the log parameters. theta = log variances, then log range."""
    v = dict(zip(names, np.exp(theta), strict=True))
    K, D = np.zeros_like(H), []
    for n in names:
        if n == "trust":
            D.append(v[n] * same)
            K += D[-1]
        elif n == "space":
            C = v[n] * np.exp(-H / v["range"])
            D.append(C)
            K += C
        elif n == "range":
            D.append(C * H / v[n])
        elif n == "noise":
            D.append(v[n] * np.eye(len(H)))
            K += D[-1]
    return K, D


def names_of(use):
    return [
        *(["trust"] if "trust" in use else []),
        *(["space", "range"] if "space" in use else []),
        "noise",
    ]


def fit(y, X, xy, trust, use=("trust", "space"), error=None, start=None, aniso=None, maxiter=60):
    names, n = names_of(use), len(y)
    H = distance(xy, xy, aniso)
    same = (trust[:, None] == trust[None]).astype(float)
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = (y - X @ b0).var()
    first = dict(trust=0.2 * s2, space=0.2 * s2, range=30.0, noise=0.6 * s2) | (start or {})
    low = dict(trust=1e-5 * s2, space=1e-5 * s2, range=RANGE[0], noise=1e-3 * s2)
    high = dict(trust=5 * s2, space=5 * s2, range=RANGE[1], noise=5 * s2)
    bounds = [(np.log(low[k]), np.log(high[k])) for k in names]
    E = np.zeros(n) if error is None else error**2

    def pieces(theta):
        K, D = parts(names, theta, H, same)
        K[np.diag_indices(n)] += E
        L = cho_factor(K, lower=True)
        Vi = cho_solve(L, np.eye(n))
        VX = Vi @ X
        A = X.T @ VX
        Ai = np.linalg.inv(A)
        P = Vi - VX @ Ai @ VX.T
        logdet = 2 * np.log(np.diag(L[0])).sum() + np.linalg.slogdet(A)[1]
        return P, D, logdet, Vi, VX, Ai

    def objective(theta):
        P, D, logdet, *_ = pieces(theta)
        r = P @ y
        g = [0.5 * ((P * d).sum() - r @ d @ r) for d in D]
        return 0.5 * (logdet + y @ r + (n - X.shape[1]) * np.log(2 * np.pi)), np.array(g)

    x0 = np.clip([np.log(first[k]) for k in names], *np.array(bounds).T)
    best = minimize(
        objective,
        x0,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(maxiter=maxiter, ftol=1e-7),
    )
    if (
        "space" in use and start is None
    ):  # more starts: the likelihood often has two maxima in the range
        for km in (1.5, 120.0):
            x1 = x0.copy()
            x1[names.index("range")] = np.log(km)
            two = minimize(
                objective,
                x1,
                jac=True,
                bounds=bounds,
                method="L-BFGS-B",
                options=dict(maxiter=maxiter, ftol=1e-7),
            )
            best = two if two.fun < best.fun else best
    _, _, _, Vi, VX, Ai = pieces(best.x)
    beta = Ai @ (VX.T @ y)
    return dict(
        params=dict(zip(names, np.exp(best.x), strict=True)),
        beta=beta,
        beta_cov=Ai,
        loglik=-best.fun,
        alpha=Vi @ (y - X @ beta),
        Vi=Vi,
        X=X,
        xy=xy,
        trust=trust,
        use=tuple(use),
        aniso=aniso,
    )


def predict(m, X, xy, trust, error=None):
    p = m["params"]
    k = np.zeros((len(X), len(m["xy"])))
    total = p["noise"] + p.get("trust", 0) + p.get("space", 0)
    if "trust" in m["use"]:
        k += p["trust"] * (trust[:, None] == m["trust"][None])
    if "space" in m["use"]:
        k += p["space"] * np.exp(-distance(xy, m["xy"], m["aniso"]) / p["range"])
    mean = X @ m["beta"] + k @ m["alpha"]
    kV = k @ m["Vi"]
    R = X - kV @ m["X"]
    var = total - (kV * k).sum(1) + np.einsum("ij,jk,ik->i", R, m["beta_cov"], R)
    if error is not None:
        var = var + error**2
    return mean, var


def surface(m, xy):
    """Spatial part alone (deviation from what the controls and the trust explain), with its standard deviation."""
    p = m["params"]
    k = p["space"] * np.exp(-distance(xy, m["xy"], m["aniso"]) / p["range"])
    kV = k @ m["Vi"]
    R = -kV @ m["X"]
    var = p["space"] - (kV * k).sum(1) + np.einsum("ij,jk,ik->i", R, m["beta_cov"], R)
    return k @ m["alpha"], np.sqrt(np.maximum(var, 0))


def crps(y, mean, var):
    s = np.sqrt(var)
    z = (y - mean) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def logscore(y, mean, var):
    return 0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var)


# ---- yes/no outcomes -----------------------------------------------------------------------------------------------
PRIOR = (
    9.0  # prior variance of the coefficients of standardised controls (weak); the intercept has 100
)


def drift(X, Z):
    s = np.r_[100.0, np.full(X.shape[1] - 1, PRIOR)]
    return (X * s) @ Z.T


def standard(X, ref=None):
    m, s = (X[:, 1:].mean(0), X[:, 1:].std(0)) if ref is None else ref
    return np.c_[np.ones(len(X)), (X[:, 1:] - m) / s], (m, s)


def mode(K, y, f):
    """Newton steps with step halving. Returns the mode, its gradient, the approximate log likelihood and the factor of B."""
    t, a, last = 2 * y - 1, None, -np.inf
    value = lambda a, f: -0.5 * a @ f - np.logaddexp(0, -t * f).sum()  # noqa: E731
    a = np.linalg.lstsq(K, f, rcond=None)[0] if f.any() else np.zeros(len(y))
    last = value(a, f)
    for _ in range(40):
        pi = expit(f)
        W = np.maximum(pi * (1 - pi), 1e-10)
        sw = np.sqrt(W)
        L = cho_factor(np.eye(len(y)) + sw[:, None] * K * sw[None], lower=True)
        b = W * f + (y - pi)
        new = b - sw * cho_solve(L, sw * (K @ b))
        step = 1.0
        while True:
            a1 = a + step * (new - a)
            f1 = K @ a1
            v = value(a1, f1)
            if v >= last - 1e-9 or step < 1e-3:
                break
            step /= 2
        done = v - last < 1e-6
        a, f, last = a1, f1, v
        if done:
            break
    pi = expit(f)
    W = np.maximum(pi * (1 - pi), 1e-10)
    sw = np.sqrt(W)
    L = cho_factor(np.eye(len(y)) + sw[:, None] * K * sw[None], lower=True)
    return f, a, last - np.log(np.diag(L[0])).sum(), W, sw, L, pi


def fit_binary(y, X, xy, trust, use=("trust", "space"), start=None, maxiter=25):
    names = [k for k in names_of(use) if k != "noise"]
    Z, ref = standard(X)
    H, same = distance(xy, xy), (trust[:, None] == trust[None]).astype(float)
    B = drift(Z, Z) + 1e-6 * np.eye(len(y))
    first = dict(trust=1.0, space=0.5, range=30.0) | (start or {})
    bounds = [
        (np.log(RANGE[0]), np.log(RANGE[1])) if k == "range" else (np.log(1e-3), np.log(50.0))
        for k in names
    ]
    state = dict(f=np.zeros(len(y)))

    def objective(theta):
        K, D = parts(names, theta, H, same) if names else (np.zeros_like(B), [])
        K = K + B
        f, a, ll, W, sw, L, pi = mode(K, y, state["f"] * 0)
        R = sw[:, None] * cho_solve(L, np.diag(sw))
        C = K - K @ R @ K
        s2 = -0.5 * np.diag(C) * (W * (1 - 2 * pi)) * 1.0
        # third derivative of the log likelihood is -W (1 - 2 pi); algorithm 5.1 uses -1/2 diag(C) times it with sign
        s2 = 0.5 * np.diag(C) * (-W * (1 - 2 * pi))
        g = []
        for d in D:
            s1 = 0.5 * a @ d @ a - 0.5 * (R * d).sum()
            b = d @ (y - pi)
            s3 = b - K @ (R @ b)
            g.append(-(s1 + s2 @ s3))
        return -ll, np.array(g)

    x0 = np.array([np.log(first[k]) for k in names])
    if names:
        best = minimize(
            objective,
            x0,
            jac=True,
            bounds=bounds,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, ftol=1e-6),
        )
        theta, ll = best.x, -best.fun
    else:
        theta, ll = x0, -objective(x0)[0]
    K = (parts(names, theta, H, same)[0] if names else 0) + B
    f, a, ll, W, sw, L, pi = mode(K, y, np.zeros(len(y)))
    return dict(
        params=dict(zip(names, np.exp(theta), strict=True)),
        loglik=ll,
        gradient=y - pi,
        sw=sw,
        L=L,
        Z=Z,
        ref=ref,
        xy=xy,
        trust=trust,
        use=tuple(use),
    )


NODE, WEIGHT = roots_hermitenorm(31)
WEIGHT = WEIGHT / WEIGHT.sum()


def predict_binary(m, X, xy, trust, parts_=("trust", "space")):
    """Probability of yes at each site, averaged over the uncertainty of the latent value."""
    p = m["params"]
    Z = standard(X, m["ref"])[0]
    k, total = drift(Z, m["Z"]), (Z**2 @ np.r_[100.0, np.full(Z.shape[1] - 1, PRIOR)])
    if "trust" in m["use"]:
        k += p["trust"] * (trust[:, None] == m["trust"][None])
        total = total + p["trust"]
    if "space" in m["use"]:
        k += p["space"] * np.exp(-distance(xy, m["xy"]) / p["range"])
        total = total + p["space"]
    mean = k @ m["gradient"]
    v = cho_solve(m["L"], (k * m["sw"]).T)
    var = np.maximum(total - ((k * m["sw"]).T * v).sum(0), 1e-9)
    return expit(mean[:, None] + np.sqrt(var)[:, None] * NODE) @ WEIGHT
