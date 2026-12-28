"""What joint forecasts add at each level, and what they show about the hospitals.

Reads the scores of reconcile.py. CRPS is in % of the mean demand of the node, averaged over nodes with equal weight. All
differences are paired by issue; 95% intervals use exponential weights on fortnights of issues.

    python hierarchy_results.py      writes HOME/hierarchy/*.csv (levels only) and private/hierarchy_sites.csv (single sites)
"""

import numpy as np
import pandas as pd
from nodes import HOME, RAM, hierarchy
from reconcile import DAYS, METHODS

MODELS = ["timexer", "lightgbm", "chronos2", "base", "large"]
INPUTS = ["none", "calendar", "flag", "temperature", "rich"]
KEPT = ["direct", "bottom", "wls", "mint"]
FEWEST = 24  # half-hours of a lead day that must be measured
OUT, PRIVATE = HOME / "hierarchy", HOME / "private"


def load(h, name):
    """Mean scores [issue, method, node, lead day, score], NaN where less than half of the day was measured."""
    a = h["base"]
    x = np.full((len(a["anchors"]), len(METHODS), len(h["S"]), DAYS, 4), np.nan)
    move = np.full(x.shape[:-1], np.nan)
    for i, b in enumerate(a["anchors"]):
        f = RAM / "scores" / name / f"{b}.npz"
        if f.exists():
            with np.load(f) as z:
                s = z["scores"].astype(float)
                ok = s[..., 0] >= FEWEST
                x[i] = np.where(ok[..., None], s[..., 1:] / np.maximum(s[..., :1], 1), np.nan)
                move[i] = z["move"]
    return x, move


def boot(x, w):
    """Sum by fortnight and weighted means. x [issue, node, day] with NaN -> [draw + 1, node]; row 0 is the plain mean."""
    block = np.arange(len(x)) // 14
    ok = np.isfinite(x)
    t = np.stack(
        [np.where(ok[block == k], x[block == k], 0).sum((0, 2)) for k in range(block.max() + 1)]
    )
    n = np.stack([ok[block == k].sum((0, 2)) for k in range(block.max() + 1)])
    v = np.vstack([np.ones(len(t)), w])
    return (v @ t) / np.maximum(v @ n, 1e-9)


def band(b):
    return b[0], *np.nanpercentile(b[1:], [2.5, 97.5])


def main():
    h = hierarchy()
    a, L = h["base"], h["levels"]
    OUT.mkdir(exist_ok=True)
    w = np.random.default_rng(3).exponential(size=(2000, 29))
    have = {
        (m, i)
        for m in MODELS
        for i in INPUTS
        if len(list((RAM / "scores" / f"{m}_{i}").glob("*[0-9].npz"))) == 399
    }
    X, rows, value, cancel, sites, trusts = {}, [], [], [], [], []
    for m, i in sorted(have, key=lambda k: (MODELS.index(k[0]), INPUTS.index(k[1]))):
        x, move = load(h, f"{m}_{i}")
        X[m, i] = x[:, [METHODS.index(k) for k in KEPT]]
        for lead in range(DAYS + 1):
            s = slice(None) if lead == 0 else slice(lead - 1, lead)
            B = {k: boot(100 * x[:, j, :, s, 0], w) for j, k in enumerate(METHODS)}
            C = {k: boot(100 * x[:, j, :, s, 1], w) for j, k in enumerate(METHODS)}
            Q = {k: boot(100 * x[:, j, :, s, 2], w) for j, k in enumerate(METHODS)}
            for level, ids in L.items():
                d = B["direct"][:, ids].mean(1)
                for k in METHODS:
                    c = B[k][:, ids].mean(1)
                    rows.append(
                        (
                            m,
                            i,
                            level,
                            lead,
                            k,
                            c[0],
                            *band(100 * (c / d - 1)),
                            C[k][0, ids].mean(),
                            Q[k][0, ids].mean(),
                            (B[k][0, ids] < B["direct"][0, ids]).mean(),
                        )
                    )
        # Absolute error in kW: how much of the site errors is left in the sums.
        kw = h["scale"]
        full = np.isfinite(x[:, 0, L["total"][0], :, 0])
        for k in ("direct", "mint"):
            c = np.where(full[:, None], x[:, METHODS.index(k), :, :, 0], np.nan)
            t = boot(c * kw[None, :, None], w)
            low = t[:, L["meter"]].sum(1)
            # If the meters missed independently, the errors of a sum would add as squares.
            alone = np.sqrt((t[:, None, L["meter"]] ** 2 * h["S"][None, :, :]).sum(2))
            for level, ids in L.items():
                cancel.append(
                    (
                        m,
                        i,
                        k,
                        level,
                        *band(100 * t[:, ids].sum(1) / low),
                        100 * alone[0, ids].sum() / low[0],
                    )
                )
            if k == "direct":
                for g, n in enumerate(L["trust"]):
                    own = h["S"][n] > 0
                    if own.sum() > 1:
                        trusts.append(
                            (
                                m,
                                i,
                                g,
                                int(own.sum()),
                                100 * t[0, n] / t[0, L["meter"]][own].sum(),
                                100 * alone[0, n] / t[0, L["meter"]][own].sum(),
                            )
                        )
        d, r = boot(100 * x[:, 0, :, :, 0], w), boot(100 * x[:, METHODS.index("mint"), :, :, 0], w)
        shift = np.nanmean(move[:, METHODS.index("mint")], (0, 2)) * 100
        for n in range(len(h["S"])):
            lo, hi = np.percentile(100 * (r[1:, n] / d[1:, n] - 1), [2.5, 97.5])
            sites.append(
                (
                    m,
                    i,
                    n,
                    h["kind"][n],
                    d[0, n],
                    r[0, n],
                    100 * (r[0, n] / d[0, n] - 1),
                    lo,
                    hi,
                    shift[n],
                )
            )
    # Value of an input by level: same model with and without it, direct and joint.
    steps = [
        ("calendar", "none", "flag"),
        ("temperature", "flag", "temperature"),
        ("temperature", "calendar", "temperature"),
        ("other weather", "temperature", "rich"),
    ]
    for m in MODELS:
        for what, before, after in steps:
            if (m, before) in X and (m, after) in X:
                for j, k in enumerate(KEPT):
                    for lead in range(DAYS + 1):
                        s = slice(None) if lead == 0 else slice(lead - 1, lead)
                        p, q = (100 * X[m, v][:, j, :, s, 0] for v in (before, after))
                        both = np.isfinite(p + q)
                        p, q = (boot(np.where(both, v, np.nan), w) for v in (p, q))
                        for level, ids in L.items():
                            value.append(
                                (
                                    m,
                                    what,
                                    k,
                                    level,
                                    lead,
                                    *band(100 * (q[:, ids].mean(1) / p[:, ids].mean(1) - 1)),
                                )
                            )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "inputs",
            "level",
            "lead",
            "method",
            "crps",
            "change",
            "lo",
            "hi",
            "cover80",
            "loss99",
            "share_better",
        ],
    )
    t.to_csv(OUT / "levels.csv", index=False)
    v = pd.DataFrame(
        value, columns=["model", "input", "method", "level", "lead", "change", "lo", "hi"]
    )
    v.to_csv(OUT / "input_value.csv", index=False)
    c = pd.DataFrame(
        cancel, columns=["model", "inputs", "method", "level", "left", "lo", "hi", "independent"]
    )
    c.to_csv(OUT / "cancellation.csv", index=False)
    u = pd.DataFrame(trusts, columns=["model", "inputs", "trust", "meters", "left", "independent"])
    u.to_csv(PRIVATE / "hierarchy_trusts.csv", index=False)
    print(
        u.groupby(["model", "inputs"], sort=False)[["meters", "left", "independent"]]
        .describe()
        .T.xs("50%", level=1)
        .round(0)
        .to_string()
    )
    pd.DataFrame(
        sites,
        columns=[
            "model",
            "inputs",
            "node",
            "kind",
            "direct",
            "mint",
            "change",
            "lo",
            "hi",
            "moved",
        ],
    ).to_csv(PRIVATE / "hierarchy_nodes.csv", index=False)
    pd.set_option("display.width", 220)
    s = t[t.lead.eq(0)]
    print(
        s.pivot_table(
            index=["model", "inputs", "level"], columns="method", values="crps", sort=False
        )[METHODS]
        .round(2)
        .to_string()
    )
    k = s[s.method.isin(["wls", "mint"])]
    print(
        k.assign(
            ci=[
                f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                for x, lo, hi in zip(k.change, k.lo, k.hi, strict=True)
            ]
        )
        .pivot_table(
            index=["model", "inputs", "method"],
            columns="level",
            values="ci",
            aggfunc="first",
            sort=False,
        )[list(L)]
        .to_string()
    )
    print(
        s.pivot_table(
            index=["model", "inputs", "level"], columns="method", values="cover80", sort=False
        )[METHODS]
        .round(0)
        .to_string()
    )
    if len(v):
        k = v[v.lead.eq(0)]
        print(
            k.assign(
                ci=[
                    f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                    for x, lo, hi in zip(k.change, k.lo, k.hi, strict=True)
                ]
            )
            .pivot_table(
                index=["model", "input", "method"],
                columns="level",
                values="ci",
                aggfunc="first",
                sort=False,
            )[list(L)]
            .to_string()
        )
    for col in ("left", "independent"):
        print(
            col,
            "\n",
            c.pivot_table(
                index=["model", "inputs", "method"], columns="level", values=col, sort=False
            )[list(L)]
            .round(0)
            .to_string(),
        )
    assert a


if __name__ == "__main__":
    main()
