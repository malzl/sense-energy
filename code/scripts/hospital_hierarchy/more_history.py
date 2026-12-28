"""Is reconciliation poor only because its weights come from two months of validation?

Exploratory. The second half of the test period is scored with two sets of weights: from the validation period only, and from the validation
period and the first half of the test period (issues that end before the second half starts). Median forecasts, mean absolute error.

    python more_history.py MODEL_INPUTS ...      writes HOME/hierarchy/more_history.csv
"""

import sys

import numpy as np
import pandas as pd
from hierarchy_results import OUT, band, boot
from nodes import RAM, hierarchy, issues
from reconcile import DAYS, Forecasts, eligible, shrunk, truth

STORE = RAM / "medians"


def medians(h, ok, name):
    f = STORE / f"{name}.npz"
    if f.exists():
        with np.load(f) as z:
            return z["b"], z["m"], z["y"]
    STORE.mkdir(exist_ok=True, mode=0o700)
    get, a = Forecasts(h, *name.split("_")), h["base"]
    b = np.r_[[k for k in issues(a, *a["split"][2:4]) if get.ready(k)], a["anchors"]]
    m, y = [], []
    for k in b:
        p, q = get(int(k))
        m.append(q[:, :, int(np.abs(p - 0.5).argmin())])
        y.append(truth(h, ok, int(k)))
    m, y = np.stack(m).astype("f"), np.stack(y).astype("f")
    np.savez(f, b=b, m=m, y=y)
    return b, m, y


def weights(e, S, w):
    """MinT (shrunk) and WLS weights from errors e [case, node] with issue numbers w."""
    keep = np.isfinite(e).any(1)
    sd = np.sqrt(np.nanmean(e**2, 0))
    C, _ = shrunk(e[keep] / sd, w[keep])
    out = {}
    for name, W in (("wls", np.diag(sd**2)), ("mint", C * sd * sd[:, None])):
        A = np.linalg.solve(W, S)
        out[name] = np.linalg.solve(S.T @ A, A.T)
    return out


def main():
    h = hierarchy()
    ok, S, kw, L, rows = eligible(h), h["S"].astype(float), h["scale"], h["levels"], []
    w = np.random.default_rng(3).exponential(size=(2000, 29))
    for name in sys.argv[1:]:
        b, m, y = medians(h, ok, name)
        first = int(np.flatnonzero(b == h["base"]["anchors"][0])[0])
        half = first + 14 * 14
        sets = {"two months": np.arange(first), "nine months": np.flatnonzero(b + 336 <= b[half])}
        e = (y - m) * kw[None, :, None]
        use = np.arange(half, len(b))
        use = use[: len(use) // 14 * 14]
        mae = {"direct": np.abs(y - m)[use]}
        for label, past in sets.items():
            parts = {"wls": [], "mint": []}
            for d in range(DAYS):
                s = slice(48 * d, 48 * d + 48)
                G = weights(
                    e[past][:, :, s].transpose(0, 2, 1).reshape(-1, len(S)),
                    S,
                    np.repeat(np.arange(len(past)), 48),
                )
                for k, g in G.items():
                    x = (
                        np.einsum("ij,ajt->ait", S @ g, m[use][:, :, s] * kw[None, :, None])
                        / kw[None, :, None]
                    )
                    parts[k].append(np.abs(y[use][:, :, s] - x))
            for k, v in parts.items():
                mae[f"{k}, {label}"] = np.concatenate(v, 2)
        bw = w[:, : len(use) // 14]
        B = {k: boot(100 * v, bw) for k, v in mae.items()}
        for k in B:
            for level, ids in L.items():
                c, d = B[k][:, ids].mean(1), B["direct"][:, ids].mean(1)
                rows.append((name, k, level, len(use), c[0], *band(100 * (c / d - 1))))
        print(name, {k: len(v) for k, v in sets.items()}, "scored issues", len(use), flush=True)
    t = pd.DataFrame(
        rows, columns=["run", "method", "level", "issues", "mae", "change", "lo", "hi"]
    )
    t.to_csv(OUT / "more_history.csv", index=False)
    s = t[t.method.ne("direct")]
    print(
        s.assign(
            v=[
                f"{x:+.1f} [{a:+.1f}, {c:+.1f}]"
                for x, a, c in zip(s.change, s.lo, s.hi, strict=True)
            ]
        )
        .pivot(index=["run", "method"], columns="level", values="v")[list(L)]
        .to_string()
    )


if __name__ == "__main__":
    main()
