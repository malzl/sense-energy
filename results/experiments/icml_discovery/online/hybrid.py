"""Partial rank reservation plus continuous reallocation of the remaining budget."""

import sys

from controls import HERE, B, P, equal, inputs, njit, np, pd, performance
from evaluate import check_causal, rolling
from success_controls import TARGETS, hit, operate
from success_test import selected

# isort: split
from score import summarize


@njit
def split(y, rank, ar, rr, continuous, ac, rc, g, k):
    n, t = y.shape
    out = np.zeros_like(y)
    for j in range(n):
        h = k
        energy = max(0.0, B - h * g)
        order = np.empty(t, dtype=np.int64)
        scores = np.empty(t)
        z = np.empty(t)
        levels = np.empty(t)
        for i in range(t):
            if h == 0 and energy <= 1e-12:
                break
            if i:
                rshift = ar * (y[j, i - 1] - rank[j, i - 1])
                cshift = ac * (y[j, i - 1] - continuous[j, i - 1])
            else:
                rshift, cshift = 0.0, 0.0
            bound = 0.0
            for s in range(i, t):
                val = max(0.0, rank[j, s] + rshift)
                rshift *= rr
                z[s] = max(0.0, continuous[j, s] + cshift)
                cshift *= rc
                bound = max(bound, z[s] - P)
                q = s - i
                while q > 0 and scores[q - 1] < val:
                    scores[q] = scores[q - 1]
                    order[q] = order[q - 1]
                    q -= 1
                scores[q] = val
                order[q] = s
            # Reserve exactly h target-size commands, including future
            # provisional ones that are free to move at the next step.
            current = 0.0
            for q in range(h):
                s = order[q]
                z[s] = max(0.0, z[s] - g)
                if s == i:
                    current = g
            if current > 0.0:
                h -= 1
            if energy > 1e-12:
                for s in range(i, t):
                    q = s - i
                    while q > 0 and levels[q - 1] < z[s]:
                        levels[q] = levels[q - 1]
                        q -= 1
                    levels[q] = z[s]
                total = 0.0
                for q in range(t - i):
                    total += levels[q]
                    bound = max(bound, (total - energy) / (q + 1))
                extra = max(0.0, min(P - current, energy, z[i] - bound))
                current += extra
                energy -= extra
            out[j, i] = current
        assert h == 0
    return out


def evaluate(domain, test=False):
    _, valid, _, final = inputs(domain)
    m, p, y = (final if test else valid)()
    profiles = {"mean": p.mean(1), "median": np.median(p, axis=1)}
    controls = selected("success_control", domain)
    c = selected("rolling", domain).iloc[0]
    ref = profiles[c.stat]
    base = rolling(ref, y, c.alpha, c.rho)
    if test:
        table = selected("hybrid", domain)
    rows = []
    for target in TARGETS:
        g = target / 100.0
        k = round(B / g)
        assert abs(k * g - B) < 1e-10
        r = controls[controls.target == target].iloc[0]
        assert r.scale == 0.0 and r.extra == 0.0
        f = profiles[r.stat]
        q = operate(f, y, r.alpha, r.rho, g, r.scale, r.extra)
        if test:
            cfg = table[table.target == target].iloc[0]
            options = [0, k, int(cfg.periods)]
        else:
            options = list(range(k + 1))
        outcomes = {}
        for h in options:

            def act(z, h=h, f=f, r=r, g=g):
                return split(z, f[: len(z)], r.alpha, r.rho, ref[: len(z)], c.alpha, c.rho, g, h)

            cmds = act(y)
            if h == 0:
                np.testing.assert_allclose(cmds, base, rtol=0.0, atol=1.0e-10)
            elif h == k:
                np.testing.assert_allclose(cmds, q, rtol=0.0, atol=1.0e-10)
            if test:
                check_causal(y, act)
            reduction = performance(y, cmds)
            outcomes[h] = dict(reduction=reduction, hit=hit(reduction, target))
        if not test:
            data = pd.DataFrame(
                [
                    dict(
                        target=target,
                        periods=h,
                        cases=len(m),
                        **{metric: equal(m, v) for metric, v in out.items()},
                    )
                    for h, out in outcomes.items()
                ]
            )
            a, b = data.iloc[0], data.iloc[-1]
            assert a.reduction > b.reduction and a.hit < b.hit
            data["weight"] = (a.reduction - b.reduction) / (b.hit - a.hit)
            data["utility"] = data.reduction + data.weight * data.hit
            data["gain"] = data.utility - data.utility.iloc[0]
            data["chosen"] = False
            data.loc[data.gain.idxmax(), "chosen"] = True
            print(domain, data[data.chosen].round(4).to_string(index=False), flush=True)
            rows.append(data)
        else:
            panels = {"full": np.ones(len(m), bool)}
            if domain == "nhs":
                panels["acute"] = m.acute.to_numpy()
            for sample, mask in panels.items():
                mt = m[mask]

                def quantities(h, outcomes=outcomes, mask=mask, cfg=cfg):
                    vals = {k: v[mask] for k, v in outcomes[h].items()}
                    vals["utility"] = vals["reduction"] + cfg.weight * vals["hit"]
                    return vals

                a, b, z = map(quantities, [0, k, int(cfg.periods)])
                # Fixed mixture weight from validation attainment.
                v = pd.read_csv(HERE / f"hybrid_validation_{domain}.csv")
                v = v[v.target == target]
                lam = np.clip(
                    (cfg.hit - v.hit.iloc[0]) / (v.hit.iloc[-1] - v.hit.iloc[0]), 0.0, 1.0
                )
                mix = {metric: (1 - lam) * a[metric] + lam * b[metric] for metric in a}
                for name, other in [("rolling", a), ("rank", b), ("mixture", mix)]:
                    tab = (
                        summarize(mt, {"history": other, "hybrid": z})
                        .query('method=="hybrid"')
                        .copy()
                    )
                    tab["ref"] = name
                    tab["ref_mean"] = tab["mean"] - tab["diff"]
                    tab["domain"], tab["sample"], tab["target"] = domain, sample, target
                    tab["weight"], tab["periods"], tab["max_periods"] = (
                        cfg.weight,
                        int(cfg.periods),
                        k,
                    )
                    tab["mixture_rank_probability"] = lam
                    rows.append(tab)
    filename = "test" if test else "validation"
    pd.concat(rows, ignore_index=True).to_csv(
        HERE / f"hybrid_{filename}_{domain}.csv", mode="x", index=False
    )


if __name__ == "__main__":
    assert sys.argv[2] in ("validation", "test")
    evaluate(sys.argv[1], sys.argv[2] == "test")
