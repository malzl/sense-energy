"""Do the errors of the hospitals still cancel in a sum on the hottest and coldest days?

Days: 24-hour windows of the test period, by the mean realised temperature of the sites (day-ahead window). Hot and cold: the 5% at each
end; the rest is "usual". For each level: bias, CRPS, coverage of the 80% interval, and the share of the meter errors
that is left in the sum (100 = all sites miss together). 95% intervals: exponential weights on fortnights of issues.

    python extreme_sums.py          writes HOME/hierarchy/extreme_sums.csv
"""

import sys

import numpy as np
import pandas as pd
from hierarchy_results import INPUTS, MODELS, OUT, load
from nodes import RAM, ROOT, hierarchy
from reconcile import METHODS


def temperature(h):
    sys.path.append(str(ROOT / "code/scripts/hospital_extremes"))
    from response import windows
    from scenario_base import panel

    with np.load(RAM.parent / "rich/realised.npz") as z:
        T = windows(panel(), z["temp"])
    w = h["scale"][h["levels"]["site"]]
    return (T[:, h["sites"]] * (w / w.sum())[None, :, None]).sum(1)


def ratio(num, den, w):
    block = np.arange(len(num)) // 14
    n = np.stack([num[block == k].sum(0) for k in range(block.max() + 1)])
    d = np.stack([den[block == k].sum(0) for k in range(block.max() + 1)])
    v = np.vstack([np.ones(len(n)), w])
    return (v @ n) / np.maximum(v @ d, 1e-9)


def main():
    h, w = hierarchy(), np.random.default_rng(3).exponential(size=(2000, 29))
    T, kw, L = temperature(h), h["scale"], h["levels"]
    lo, hi = np.quantile(T[:, 0], [0.05, 0.95])
    kinds = {"cold": lo > T, "usual": (lo <= T) & (hi >= T), "hot": hi < T}
    print(
        "thresholds",
        lo.round(1),
        hi.round(1),
        "deg C; day-ahead windows",
        {k: int(v[:, 0].sum()) for k, v in kinds.items()},
        "fortnights",
        {k: int(np.unique(np.where(v.any(1))[0] // 14).size) for k, v in kinds.items()},
    )
    rows, rises = [], []
    for m in MODELS:
        for i in INPUTS:
            if len(list((RAM / "scores" / f"{m}_{i}").glob("*[0-9].npz"))) < 399:
                continue
            x, _ = load(h, f"{m}_{i}")
            for k in ("direct", "bottom", "mint"):
                y = x[:, METHODS.index(k)]  # issue, node, day, score
                for kind, use in kinds.items():
                    full = np.isfinite(y[..., 0]) & use[:, None]
                    all_meters = full.all(1, keepdims=True)  # the sum itself must be measured
                    e = np.where(all_meters & full, y[..., 0], 0) * kw[None, :, None]
                    for level, ids in L.items():
                        out = []
                        for j in (0, 1, 3):  # CRPS, coverage, bias: mean over the nodes of a level
                            r = ratio(
                                np.where(full, 100 * y[..., j], 0)[:, ids].sum(2),
                                full[:, ids].sum(2),
                                w,
                            )
                            out += [
                                r[0].mean(),
                                *np.nanpercentile(
                                    np.where(r[1:] == 0, np.nan, r[1:]).mean(1), [2.5, 97.5]
                                ),
                            ]
                        left = ratio(
                            100 * e[:, ids].sum((1, 2))[:, None],
                            e[:, L["meter"]].sum((1, 2))[:, None],
                            w,
                        )[:, 0]
                        band = (
                            np.percentile(left[1:][left[1:] > 0], [2.5, 97.5])
                            if (left[1:] > 0).any()
                            else (np.nan, np.nan)
                        )
                        rows.append(
                            (
                                m,
                                i,
                                k,
                                kind,
                                level,
                                *out,
                                left[0],
                                *band,
                                int(all_meters[:, 0, 0].sum()),
                            )
                        )
                # Rise of the CRPS against usual days, and the same rise relative to the rise at the sites.
                full = np.isfinite(y[..., 0])
                C = {
                    q: {
                        l: ratio(
                            np.where(full & u[:, None], 100 * y[..., 0], 0)[:, ids].sum(2),
                            (full & u[:, None])[:, ids].sum(2),
                            w,
                        )
                        for l, ids in L.items()  # noqa: E741
                    }
                    for q, u in kinds.items()
                }  # noqa: E741
                for kind in ("cold", "hot"):
                    rise = {
                        l: np.where(C[kind][l] == 0, np.nan, C[kind][l]).mean(1)
                        / C["usual"][l].mean(1)
                        for l in L  # noqa: E741
                    }  # noqa: E741
                    for l in L:  # noqa: E741
                        r, e = 100 * (rise[l] - 1), 100 * (rise[l] - rise["site"])
                        rises.append(
                            (
                                m,
                                i,
                                k,
                                kind,
                                l,
                                r[0],
                                *np.nanpercentile(r[1:], [2.5, 97.5]),
                                e[0],
                                *np.nanpercentile(e[1:], [2.5, 97.5]),
                            )
                        )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "inputs",
            "method",
            "days",
            "level",
            "crps",
            "crps_lo",
            "crps_hi",
            "cover80",
            "cover_lo",
            "cover_hi",
            "bias",
            "bias_lo",
            "bias_hi",
            "left",
            "left_lo",
            "left_hi",
            "n_day_ahead",
        ],
    )
    t.to_csv(OUT / "extreme_sums.csv", index=False)
    u = pd.DataFrame(
        rises,
        columns=[
            "model",
            "inputs",
            "method",
            "days",
            "level",
            "rise",
            "lo",
            "hi",
            "beyond_sites",
            "beyond_lo",
            "beyond_hi",
        ],
    )
    u.to_csv(OUT / "extreme_rise.csv", index=False)
    pd.set_option("display.width", 220)
    q = u[u.method.eq("bottom")]
    for a in ("rise lo hi", "beyond_sites beyond_lo beyond_hi"):
        a = a.split()
        print(a[0], "bottom-up")
        print(
            q.assign(
                v=[f"{x:+.0f} [{lo:+.0f}, {hi:+.0f}]" for x, lo, hi in q[a].itertuples(index=False)]
            )
            .pivot(index=["days", "model", "inputs"], columns="level", values="v")[list(L)]
            .to_string()
        )
    s = t[t.method.isin(["direct", "mint"])]
    for v in ("bias", "crps", "cover80", "left"):
        print(v)
        print(
            s.pivot_table(
                index=["model", "inputs", "method", "days"], columns="level", values=v, sort=False
            )[list(L)]
            .round(1)
            .to_string()
        )
    print(
        t[t.level.eq("total") & t.method.eq("direct")][
            [
                "model",
                "inputs",
                "days",
                "left",
                "left_lo",
                "left_hi",
                "bias",
                "bias_lo",
                "bias_hi",
                "n_day_ahead",
            ]
        ]
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()
