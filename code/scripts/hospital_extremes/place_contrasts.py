"""Do changes in extreme weather, and gains from joint forecasts, differ by place or by type of hospital?

Six contrasts for each outcome: northern against southern England, London against the rest, rural against urban, acute
hospitals against the others, other inpatient against other clinical sites, and sites with against sites without combined heat
and power. The three contrasts of place hold the clinical group and CHP fixed. Every trust has the same weight in an interval:
exponential weights on the 18 trusts. Interval of a single contrast 95%, and 99.2% for six contrasts together.
Moran's I tests whether near sites are alike after the clinical group is removed.

    python place_contrasts.py       writes place_contrasts.csv (no single site)
"""

import sys

import numpy as np
import pandas as pd
from scenario_base import HOME, PRIVATE, ROOT, panel
from sites import moran

sys.path.append(str(ROOT / "code/scripts/hospital_weather_profiles"))
CONTRASTS = ["north", "london", "rural", "acute", "inpatient", "chp"]


def traits(a):
    from rural_urban import classify

    names = (
        pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv")
        .set_index("site")
        .region.reindex(a["site"])
        .str.upper()
    )
    code = pd.Series(a["region"]).groupby(names.to_numpy()).nunique()
    assert (code == 1).all(), "region names do not match the codes of the panel"
    r = names.str
    north, london = r.startswith("NORTH").to_numpy(), r.startswith("LONDON").to_numpy()
    south = (r.startswith("SOUTH") | r.startswith("EAST")).to_numpy()
    rural = (classify(a["coords"][:, 0], a["coords"][:, 1]).kind == "rural").to_numpy()
    g, chp = a["service"], a["chp"] > 0
    every = np.ones(77, bool)
    return (
        dict(
            north=(north, north | south),
            london=(london, every),
            rural=(rural, every),
            acute=(g == 0, every),
            inpatient=(g == 1, g > 0),
            chp=(chp, every),
        ),
        g,
        chp,
    )


def contrast(v, on, use, fixed, trust, w):
    """Difference between the two groups for each draw of trust weights (weighted least squares)."""
    k = use & np.isfinite(v)
    X = np.column_stack(
        [np.ones(k.sum()), on[k], *(f[k] for f in fixed if 0 < f[k].sum() < k.sum())]
    ).astype(float)
    if np.linalg.matrix_rank(X) < X.shape[1] or min(on[k].sum(), (~on[k]).sum()) < 3:
        return None
    u = w[:, trust[k]]
    A = np.einsum("dn,ni,nj->dij", u, X, X)
    b = np.einsum("dn,ni,n->di", u, X, v[k])
    return (
        np.linalg.solve(A + 1e-9 * np.eye(X.shape[1]), b[..., None])[:, 1, 0],
        k.sum(),
        on[k].sum(),
    )


def outcomes(a):
    out = {}
    f = PRIVATE / "rich_sites.npz"
    if f.exists():
        with np.load(f) as z:
            out.update({f"change|{k}": z[k] for k in z.files if "@" not in k})
    f = PRIVATE / "hierarchy_nodes.csv"
    if f.exists():
        sys.path.append(str(ROOT / "code/scripts/hospital_hierarchy"))
        from nodes import hierarchy

        h = hierarchy()
        t = pd.read_csv(f)
        for (m, i), d in t.groupby(["model", "inputs"]):
            d = d.set_index("node").loc[h["levels"]["site"]]
            for k in ("change", "direct", "moved"):
                v = np.full(77, np.nan)
                v[h["sites"]] = d[k]
                out[f"joint {k}|{m}|{i}"] = v
    return out


def main():
    a = panel()
    sets, g, chp = traits(a)
    print({k: (int(on[use].sum()), int(use.sum())) for k, (on, use) in sets.items()})
    trust = pd.factorize(a["trust"])[0]
    w = np.vstack(
        [
            np.ones(trust.max() + 1),
            np.random.default_rng(4).exponential(size=(2000, trust.max() + 1)),
        ]
    )
    rows = []
    for name, v in outcomes(a).items():
        for c in CONTRASTS:
            on, use = sets[c]
            fixed = (
                [g == 0, g == 1, chp]
                if c in ("north", "london", "rural")
                else [chp]
                if c in ("acute", "inpatient")
                else [g == 0, g == 1]
            )
            r = contrast(v, on, use, fixed, trust, w)
            if r is not None:
                d, n, m = r
                rows.append(
                    (name, c, m, n - m, d[0], *np.nanpercentile(d[1:], [2.5, 97.5, 0.4, 99.6]))
                )
        k = np.isfinite(v)
        if k.sum() > 40:
            x = v[k] - pd.Series(v[k]).groupby(g[k]).transform("mean").to_numpy()
            i, p = moran(x, a["coords"][k])
            rows.append(
                (name, "near sites alike (Moran)", k.sum(), 0, i, np.nan, np.nan, np.nan, p)
            )
    t = pd.DataFrame(
        rows,
        columns=["outcome", "contrast", "n_on", "n_off", "difference", "lo", "hi", "lo6", "hi6"],
    )
    t.to_csv(HOME / "place_contrasts.csv", index=False)
    s = t[~t.contrast.str.startswith("near")]
    s = s.assign(
        v=[
            f"{d:+.1f} [{x:+.1f}, {y:+.1f}]{'*' if x * y > 0 else ''}{'*' if p * q > 0 else ''}"
            for d, x, y, p, q in zip(s.difference, s.lo, s.hi, s.lo6, s.hi6, strict=True)
        ]
    )
    pd.set_option("display.width", 250)
    print(
        s.pivot(index="outcome", columns="contrast", values="v")[
            [c for c in CONTRASTS if c in set(s.contrast)]
        ].to_string()
    )
    print(
        t[t.contrast.str.startswith("near")][["outcome", "difference", "hi6"]]
        .rename(columns=dict(difference="moran", hi6="p"))
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
