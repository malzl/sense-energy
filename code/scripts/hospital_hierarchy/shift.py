"""Do the forecasts of trusts, regions and the sum carry information that the forecasts of the sites do not have?

Exploratory, added after the first results: MinT widened the forecasts of Chronos-3 Base and made them worse. Here only the
medians are reconciled. Every node keeps the spread of its own forecast, moved by (reconciled median - own median). The CRPS comes
from the quantiles directly (no draws). Weights from the validation period, as in reconcile.py.

    python shift.py MODEL_INPUTS ...       writes HOME/hierarchy/shift.csv (one row for each run, method and level)
"""

import sys

import numpy as np
import pandas as pd
from hierarchy_results import OUT, band, boot
from nodes import RAM, hierarchy
from reconcile import DAYS, Forecasts, eligible, truth


def crps(p, q, y):
    """Twice the pinball loss, integrated over the quantile levels: node, half-hour."""
    width = np.diff(np.r_[0, (p[1:] + p[:-1]) / 2, 1])
    d = y[..., None] - q
    return 2 * (np.maximum(p * d, (p - 1) * d) * width).sum(-1)


def main():
    h = hierarchy()
    ok, S, kw, L = eligible(h), h["S"].astype(float), h["scale"], h["levels"]
    w = np.random.default_rng(3).exponential(size=(2000, 29))
    f = OUT / "shift.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    rows = []
    for name in sys.argv[1:]:
        get = Forecasts(h, *name.split("_"))
        with np.load(RAM / f"weights_{name}.npz") as z:
            G = {"direct": None, "wls": z["G_wls"], "mint": z["G_mint"], "bottom": z["G_bottom"]}
        out = {k: [] for k in G}
        for b in h["base"]["anchors"]:
            p, q = get(int(b))
            y, mid = truth(h, ok, int(b)), q[:, :, int(np.abs(p - 0.5).argmin())]
            for k, g in G.items():
                m = (
                    mid
                    if g is None
                    else np.concatenate(
                        [
                            S @ g[d] @ (mid[:, 48 * d : 48 * d + 48] * kw[:, None]) / kw[:, None]
                            for d in range(DAYS)
                        ],
                        1,
                    )
                )
                e = np.stack(
                    [crps(p, np.maximum(q + (m - mid)[..., None], 0), y), np.abs(m - y)]
                ).reshape(2, len(S), DAYS, 48)
                n = np.isfinite(e).sum(-1)
                out[k].append(np.where(n >= 24, np.nansum(e, -1) / np.maximum(n, 1), np.nan))
        B = {k: [boot(100 * np.stack(v)[:, j], w) for j in (0, 1)] for k, v in out.items()}
        for k in G:
            for level, ids in L.items():
                for j, score in enumerate(("CRPS", "MAE")):
                    c, d = B[k][j][:, ids].mean(1), B["direct"][j][:, ids].mean(1)
                    rows.append((name, k, level, score, c[0], *band(100 * (c / d - 1))))
        print(name, flush=True)
    t = pd.DataFrame(
        rows, columns=["run", "method", "level", "score", "value", "change", "lo", "hi"]
    )
    if len(old):
        t = pd.concat([old[~old.run.isin(sys.argv[1:])], t])
    t.to_csv(f, index=False)
    s = t[t.run.isin(sys.argv[1:]) & t.method.ne("direct")]
    print(
        s.assign(
            v=[
                f"{x:+.1f} [{a:+.1f}, {b:+.1f}]"
                for x, a, b in zip(s.change, s.lo, s.hi, strict=True)
            ]
        )
        .pivot(index=["run", "score", "method"], columns="level", values="v")[list(L)]
        .to_string()
    )
    print(
        t[t.run.isin(sys.argv[1:]) & t.method.eq("direct")]
        .pivot(index=["run", "score"], columns="level", values="value")[list(L)]
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
