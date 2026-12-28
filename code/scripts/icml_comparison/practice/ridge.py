"""Ridge regression: optimism at every forecast origin in closed form, against explicit cross-fitting.

One output, training inputs x_i(s), G = (X'X + lam I)^-1, cross-leverage H(t) = x(t)' G x(s), in-sample
residuals r(t). Removing the pair of dates B gives, exactly,
    e_B(s) = (I - H_BB(s))^-1 r_B(s),    e_B(t) = r_B(t) + H_BB(t) e_B(s),
so one fit yields its optimism e(t)^2 - r(t)^2 at every origin. The script compares this with the loss of
the same fit on held-out dates. Inputs count back from the forecast origin, as in the neural models, or
keep the same column for the same reading at every origin. CPU only, aggregates only.

    python ridge.py sense
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "code/scripts/icml_comparison" / d) for d in ("recall", "overlap")]
OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
ORIGINS = np.arange(335, 352)  # readings known at each origin, 16:00 to midnight
CTX = 335  # readings used from every origin, so that 16:00 has a full input too


def rows(src):
    import forecast_transfer as ft

    x, _, _, g, day = ft.ordered(src)
    return np.asarray(x, float).reshape(-1, 399), g.repeat(2), day.ravel()


def inputs(x, known, fixed, dow):
    """Design matrix at one origin. The first 335 readings set level and scale, so both are the same everywhere."""
    base = x[:, :CTX]
    m, s = base.mean(1, keepdims=True), base.std(1, keepdims=True).clip(1e-4)
    z = (x - m) / s
    if fixed:
        a = np.zeros((len(x), 351))
        a[:, :known] = z[:, :known]
    else:
        a = z[:, known - CTX : known]
    cal = np.eye(7)[dow]
    return np.column_stack([a / np.sqrt(CTX), cal]), z[:, 351:]


def fit(a, y, lam):
    g = np.linalg.inv(a.T @ a + lam * np.eye(a.shape[1]))
    return g, g @ (a.T @ y)


def closed(a, y, s, g, b):
    """Residuals and leave-pair-out errors at all origins. Rows 2k and 2k+1 are the dates of one pair."""
    t, n, p = a.shape
    left = (a[s] @ g).reshape(n // 2, 2, p)
    h = np.einsum("tkip,kjp->tkij", a.reshape(t, n // 2, 2, p), left, optimize=True)
    r = (y[None] - a @ b).reshape(t, n // 2, 2, -1)
    e_s = np.linalg.solve(np.eye(2) - h[s], r[s])
    e = r + h @ e_s[None]
    return r.reshape(t, n, -1), e.reshape(t, n, -1), np.diagonal(h, axis1=2, axis2=3).reshape(t, n)


def folds(n, rep):
    order = np.random.default_rng([881206, rep]).permutation(n // 2)
    f = np.empty(n // 2, int)
    for k, b in enumerate(np.array_split(order, 5)):
        f[b] = k
    return f.repeat(2)


def main(src):
    x, g, day = rows(src)
    out = []
    dow = day % 7
    for fixed in (False, True):
        parts = [inputs(x, known, fixed, dow) for known in ORIGINS]
        full, y0 = np.stack([q[0] for q in parts]), parts[0][1]
        for share in (1.0, 0.5, 0.25):
            keep = np.sort(np.random.default_rng(881207).permutation(len(y0) // 2)[: int(share * len(y0) / 2)])
            keep = np.stack([2 * keep, 2 * keep + 1], 1).ravel()
            a, y = full[:, keep], y0[keep]
            for lam in (0.1, 1.0, 10.0):
                for s in (1, 16):
                    acc = np.zeros((4, 17))
                    for rep in range(4):
                        f = folds(len(y), rep)
                        for k in range(5):
                            tr = f != k
                            gg, b = fit(a[s, tr], y[tr], lam)
                            r, e, h = closed(a[:, tr], y[tr], s, gg, b)
                            held = ((y[None, ~tr] - a[:, ~tr] @ b) ** 2).mean((1, 2))
                            acc += np.stack([(r**2).mean((1, 2)), (e**2).mean((1, 2)), held, h.mean(1)]) / 20
                    for t in range(17):
                        out.append([src, fixed, share, len(keep), lam, "16:30" if s == 1 else "00:00", t - 1, *acc[:, t]])
    d = pd.DataFrame(out, columns=["src", "fixed", "share", "n", "lam", "trained", "extra", "inside", "predicted", "held", "cross"])
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f"ridge_{src}.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    main(sys.argv[1])
