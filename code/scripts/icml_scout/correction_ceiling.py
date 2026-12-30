# ruff: noqa: UP031
"""Ceiling of the proposed two-sided correction: one positive factor for the lower and one for the upper distances from the median.
Uses the other study's loaders and cached forecasts unchanged. Hindsight rows use the later outcomes and are upper bounds only.
  hindsight task  : best pair of factors per task, chosen on the later cases themselves
  hindsight lead  : best pair per task and lead (overfits; loose upper bound)
  local           : pair chosen on the earlier cases of the same task (deployable)
  one for all     : pair chosen on the earlier cases of all tasks of that model (deployable, simplest transfer)
  other families  : pair chosen on the earlier cases of the tasks of all other dataset families (deployable, transfer to an unseen family)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "icml_routes"))
mode = sys.argv[1]
sys.argv = [sys.argv[0]] + (
    {"fev": ["--fev"], "power": [], "sense": ["--sense"], "weather": ["--weather"]}[mode]
)
from spread_parts import pinball  # noqa: E402
from spread_validation import TAU, centered, power, public, weather  # noqa: E402

G = np.exp(np.linspace(-np.log(2.5), np.log(2.5), 61))
ONE = 30  # noqa: E702
assert abs(G[ONE] - 1) < 1e-12
LO, HI = slice(0, 4), slice(5, 9)


def side(z, e, sl):
    """[lead, grid] summed twice-pinball loss of one side for every factor, and count of cases."""
    tau = TAU[sl]
    r = e[:, :, None, None] - G[None, None, :, None] * z[:, :, None, sl]  # [n, lead, grid, 4]
    return (2 * np.maximum(tau * r, (tau - 1) * r)).sum((0, 3))  # [lead, grid]


store = {}


def collect(domain, model, name, train, test):
    q, y = train[0], train[1]
    r, t = test[0], test[1]  # noqa: E702
    zt, et = centered(q, y)
    z, e = centered(r, t)  # noqa: E702
    base = pinball(e[:, :, None] - z).sum()
    lo, hi = side(z, e, LO), side(z, e, HI)
    mid = base - lo[:, ONE].sum() - hi[:, ONE].sum()
    assert mid > -1e-9 * base
    store[(domain, model, name)] = dict(
        n=len(e),
        base=base,
        lo=lo,
        hi=hi,
        tlo=side(zt, et, LO),
        thi=side(zt, et, HI),
        tbase=pinball(et[:, :, None] - zt).sum(),
    )


{"fev": public, "power": power, "sense": power, "weather": weather}[mode](collect)

fam = {}
if mode == "fev":
    from duration_data import tasks

    fam = {name: family for name, family, *_ in tasks()}


def gain(d, ilo, ihi):
    """ilo, ihi: grid index per lead (array) or scalar."""
    L = d["lo"].shape[0]
    a = np.arange(L)  # noqa: E702
    new = (
        d["base"]
        - d["lo"][:, ONE].sum()
        - d["hi"][:, ONE].sum()
        + d["lo"][a, ilo].sum()
        + d["hi"][a, ihi].sum()
    )
    return 100 * (1 - new / d["base"])


for model in sorted({k[1] for k in store}):
    keys = [k for k in store if k[1] == model]
    rows = {
        c: []
        for c in [
            "hindsight task",
            "hindsight lead",
            "hindsight one factor",
            "local",
            "one for all",
            "other families",
        ]
    }
    fac = []
    # pooled earlier losses with equal task weights
    pool_lo = sum(store[k]["tlo"].sum(0) / store[k]["tbase"] for k in keys)
    pool_hi = sum(store[k]["thi"].sum(0) / store[k]["tbase"] for k in keys)  # noqa: E702
    for k in keys:
        d = store[k]
        a, b = d["lo"].sum(0).argmin(), d["hi"].sum(0).argmin()
        rows["hindsight task"].append(gain(d, a, b))
        fac.append((G[a], G[b]))  # noqa: E702
        rows["hindsight lead"].append(gain(d, d["lo"].argmin(1), d["hi"].argmin(1)))
        c = (d["lo"].sum(0) + d["hi"].sum(0)).argmin()
        rows["hindsight one factor"].append(gain(d, c, c))  # noqa: E702
        rows["local"].append(gain(d, d["tlo"].sum(0).argmin(), d["thi"].sum(0).argmin()))
        rows["one for all"].append(gain(d, pool_lo.argmin(), pool_hi.argmin()))
        if fam:
            others = [j for j in keys if fam[j[2]] != fam[k[2]]]
            olo = sum(store[j]["tlo"].sum(0) / store[j]["tbase"] for j in others)
            ohi = sum(store[j]["thi"].sum(0) / store[j]["tbase"] for j in others)  # noqa: E702
            rows["other families"].append(gain(d, olo.argmin(), ohi.argmin()))
    n = len(keys)
    print(
        f"\n## {mode} · {model}: {n} task(s), {sum(store[k]['n'] for k in keys)} later cases. Reduction in twice-pinball loss against the original forecast, per cent, equal task weights"
    )
    print(
        "   %-22s %8s %8s %10s %8s %8s %12s"
        % ("rule", "mean", "median", "better", "worse", "worst", "under 1 %")
    )  # noqa: UP031
    for c, v in rows.items():
        if not v:
            continue  # noqa: E701
        v = np.array(v)
        print(
            "   %-22s %8.2f %8.2f %7d/%-2d %5d/%-2d %8.2f %9d/%-2d"
            % (
                c,
                v.mean(),
                np.median(v),
                (v > 1e-9).sum(),
                n,
                (v < -1e-9).sum(),
                n,
                v.min(),
                (v < 1).sum(),
                n,
            )
        )  # noqa: UP031
    f = np.array(fac)
    print(
        f"   hindsight factors, lower side: median {np.median(f[:, 0]):.2f} (range {f[:, 0].min():.2f} to {f[:, 0].max():.2f}); upper side: median {np.median(f[:, 1]):.2f} (range {f[:, 1].min():.2f} to {f[:, 1].max():.2f})"
    )
    print(
        f"   one-for-all factors from earlier cases: lower {G[pool_lo.argmin()]:.2f}, upper {G[pool_hi.argmin()]:.2f}"
    )
    if mode == "fev":
        top = sorted(zip(rows["hindsight task"], [k[2] for k in keys]), reverse=True)[:4]  # noqa: B905
        print("   largest hindsight gains:", ", ".join(f"{t} {g:.1f}%" for g, t in top))
