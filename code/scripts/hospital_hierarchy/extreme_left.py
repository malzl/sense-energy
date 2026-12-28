"""Do the sites of a trust or region miss together more often on hot and cold days?

A larger rise of the error at trusts than at sites on hot days (extreme_rise.csv) can also come from weights: a trust is
dominated by its large hospitals. Here the comparison is inside each trust or region with several meters, in kW: error of the sum
(sum of the meter forecasts) divided by the summed errors of its meters, for windows in which all its meters were measured. 100 means that all
meters miss together. 95% intervals: exponential weights on fortnights of issues.

    python extreme_left.py          writes HOME/hierarchy/extreme_left.csv
"""

import numpy as np
import pandas as pd
from extreme_sums import ratio, temperature
from hierarchy_results import INPUTS, MODELS, OUT, load
from nodes import RAM, hierarchy
from reconcile import METHODS


def main():
    h, w = hierarchy(), np.random.default_rng(3).exponential(size=(2000, 29))
    T, kw, L, S = temperature(h), h["scale"], h["levels"], h["S"] > 0
    lo, hi = np.quantile(T[:, 0], [0.05, 0.95])
    kinds = {"cold": lo > T, "usual": (lo <= T) & (hi >= T), "hot": hi < T}
    rows = []
    for m in MODELS:
        for i in INPUTS:
            if len(list((RAM / "scores" / f"{m}_{i}").glob("*[0-9].npz"))) < 399:
                continue
            x, _ = load(h, f"{m}_{i}")
            e = x[:, METHODS.index("bottom"), :, :, 0] * kw[None, :, None]
            for level in ("trust", "region"):
                num, den = {k: 0 for k in kinds}, {k: 0 for k in kinds}
                windows = {k: 0 for k in kinds}
                for n in L[level]:
                    own = np.flatnonzero(S[n])  # meters are the first nodes
                    if len(own) < 2:
                        continue
                    t, s = e[:, n], e[:, own].sum(1)
                    ok = np.isfinite(t) & np.isfinite(s)
                    size = kw[n] if level else 1
                    for (
                        k,
                        use,
                    ) in kinds.items():  # every trust counts alike: errors relative to its demand
                        num[k] = num[k] + np.where(ok & use, t, 0).sum(1) / size
                        den[k] = den[k] + np.where(ok & use, s, 0).sum(1) / size
                        windows[k] += int((ok & use).sum())
                R = {k: 100 * ratio(num[k][:, None], den[k][:, None], w)[:, 0] for k in kinds}
                for k in kinds:
                    v, d = np.where(R[k] == 0, np.nan, R[k]), None
                    d = v - R["usual"]
                    rows.append(
                        (
                            m,
                            i,
                            level,
                            k,
                            windows[k],
                            v[0],
                            *np.nanpercentile(v[1:], [2.5, 97.5]),
                            d[0],
                            *np.nanpercentile(d[1:], [2.5, 97.5]),
                        )
                    )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "inputs",
            "level",
            "days",
            "windows",
            "left",
            "lo",
            "hi",
            "difference",
            "d_lo",
            "d_hi",
        ],
    )
    t.to_csv(OUT / "extreme_left.csv", index=False)
    f = lambda a: [f"{x:.0f} [{p:.0f}, {q:.0f}]" for x, p, q in a.itertuples(index=False)]  # noqa: E731
    print(
        t.assign(v=f(t[["left", "lo", "hi"]]))
        .pivot(index=["level", "model", "inputs"], columns="days", values="v")[list(kinds)]
        .to_string()
    )
    s = t[t.days.ne("usual")]
    print(
        s.assign(
            v=[
                f"{x:+.1f} [{p:+.1f}, {q:+.1f}]"
                for x, p, q in s[["difference", "d_lo", "d_hi"]].itertuples(index=False)
            ]
        )
        .pivot(index=["level", "model", "inputs"], columns="days", values="v")
        .to_string()
    )
    print(
        t[t.model.eq("base") & t.inputs.eq("temperature")][["level", "days", "windows"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
