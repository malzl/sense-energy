"""Matched utility comparisons for the rule which reserves part of the budget."""

import sys
from itertools import product

from controls import HERE, B, P, equal, inputs, njit, np, pd, performance
from evaluate import check_causal, rolling
from hybrid import split
from success_controls import TARGETS, hit, operate
from success_test import selected

# isort: split
from score import summarize

CAPS = (2, 2.25, 2.5, 3, 4, 5, 5.25, 5.5, 6, 7.5, 10, 10.25, 10.5, 11, 12.5, 15, 17.5, 20)
SCALES = (0.5, 0.75, 1.0, 1.25, 1.5)
GRID = np.asarray(list(product(np.asarray(CAPS) / 100.0, SCALES, (0.0, 1.0))), dtype=float)
# The final grid column selects the continuous rule. Zero means stop at the
# smallest attainable peak. One redistributes spare energy to other periods.


@njit
def action(x, n, current, tank, cap, scale, redistribute):
    if tank <= 1e-12:
        return 0.0
    # Solve sum min(cap, (x_s - h)_+) = scale*tank in descending order.
    # Without redistribution, stop earlier if the highest slot hits its cap.
    if redistribute and scale * tank >= n * cap:
        return min(current, tank, cap)
    level = x[0] - scale * tank
    lo = 0
    hi = 1
    while True:
        if hi < n and x[hi] > level:
            level += (x[hi] - level) / (hi - lo + 1)
            hi += 1
        elif redistribute and x[lo] - level > cap:
            if hi - lo == 1:
                if hi == n:
                    return min(current, tank, cap)
                level += (x[hi] - level) / 2.0
                hi += 1
            level -= (x[lo] - level - cap) / (hi - lo - 1)
            lo += 1
        else:
            break
    if not redistribute:
        level = max(level, x[0] - cap)
    return max(0.0, min(cap, tank, current - max(0.0, level)))


@njit
def continuous(y, profile, alpha, rho, grid, commands):
    n, t = y.shape
    values = np.zeros((len(grid), n))
    for j in range(n):
        levels = np.empty(t)
        tank = np.full(len(grid), B)
        for i in range(t):
            shift = 0.0 if i == 0 else alpha * (y[j, i - 1] - profile[j, i - 1])
            current = max(0.0, profile[j, i] + shift)
            for s in range(i, t):
                f = max(0.0, profile[j, s] + shift)
                q = s - i
                while q > 0 and levels[q - 1] < f:
                    levels[q] = levels[q - 1]
                    q -= 1
                levels[q] = f
                shift *= rho
            for k in range(len(grid)):
                a = action(
                    levels, t - i, current, tank[k], grid[k, 0], grid[k, 1], grid[k, 2] > 0.0
                )
                if len(grid) == 1:
                    commands[j, i] = a
                values[k, j] = max(values[k, j], y[j, i] - a)
                tank[k] -= a
        peak = y[j].max()
        for k in range(len(grid)):
            values[k, j] = 100 * (peak - values[k, j])
    return values


def cmds(y, profile, alpha, rho, grid):
    ret = np.empty_like(y)
    z = continuous(y, profile, alpha, rho, grid.reshape(1, -1), ret)
    np.testing.assert_allclose(performance(y, ret), z[0], rtol=0.0, atol=1.0e-10)
    return ret


def load(domain, test):
    _, valid, _, final = inputs(domain)
    m, p, y = (final if test else valid)()
    profiles = {"mean": p.mean(1), "median": np.median(p, axis=1)}
    cfg = selected("rolling", domain).iloc[0]
    ref = profiles[cfg.stat]
    base = rolling(ref, y, cfg.alpha, cfg.rho)
    return m, profiles, y, cfg, ref, base


def validate(domain):
    m, profiles, y, c, ref, base = load(domain, False)
    r = selected("success_control", domain)
    h = selected("hybrid", domain)
    grid = pd.read_csv(HERE / f"rolling_validation_{domain}.csv")
    w = 1.0 / m.groupby("j").j.transform("size").to_numpy()
    w /= w.sum()
    candidates = []
    for i, cfg in grid.iterrows():
        z = continuous(y, profiles[cfg.stat], cfg.alpha, cfg.rho, GRID, np.empty((1, 1)))
        tab = pd.DataFrame(GRID, columns=["cap", "scale", "redistribute"])
        tab["stat"], tab["alpha"], tab["rho"] = cfg.stat, cfg.alpha, cfg.rho
        tab["reduction"] = z @ w
        mask = (tab.cap == P) & (tab.scale == 1.0) & (tab.redistribute == 0.0)
        np.testing.assert_allclose(
            tab.loc[mask, "reduction"].iloc[0], cfg["mean"], atol=1e-9, rtol=0.0
        )
        for g in TARGETS:
            tab[f"hit_{g}"] = hit(z, g) @ w
        candidates.append(tab)
        if i % 10 == 0:
            print(domain, "checked", i + 1, "profiles", flush=True)
    table = pd.concat(candidates, ignore_index=True)
    rows = []
    for g in TARGETS:
        rc = r[r.target == g].iloc[0]
        weight = h[h.target == g].iloc[0].weight
        rank = operate(profiles[rc.stat], y, rc.alpha, rc.rho, g / 100.0, 0.0, 0.0)
        uc = table.reduction + weight * table[f"hit_{g}"]
        table[f"selected_{g}"] = False
        table.loc[uc.idxmax(), f"selected_{g}"] = True
        for frac in np.linspace(0, 1, 101):
            z = performance(y, (1.0 - frac) * base + frac * rank)
            rows.append(
                dict(
                    target=g,
                    rank_weight=frac,
                    reduction=equal(m, z),
                    hit=equal(m, hit(z, g)),
                    utility=equal(m, z + weight * hit(z, g)),
                )
            )
        print(
            domain,
            g,
            "best continuous",
            round(uc.max(), 3),
            "blended",
            round(max(v["utility"] for v in rows if v["target"] == g), 3),
            flush=True,
        )
    mix = pd.DataFrame(rows)
    mix["chosen"] = False
    mix.loc[mix.groupby("target").utility.idxmax(), "chosen"] = True
    mix.to_csv(HERE / f"blend_validation_{domain}.csv", mode="x", index=False)
    table.to_csv(
        HERE / f"continuous_validation_{domain}.csv", mode="x", index=False, float_format="%.12g"
    )


def test(domain):
    m, profiles, y, c, ref, base = load(domain, True)
    targets = selected("success_control", domain)
    h = selected("hybrid", domain)
    blend = selected("blend", domain)
    table = pd.read_csv(HERE / f"continuous_validation_{domain}.csv")
    result = []
    for g in TARGETS:
        r = targets[targets.target == g].iloc[0]
        cfg = h[h.target == g].iloc[0]
        p = blend[blend.target == g].iloc[0].rank_weight
        a = table[table[f"selected_{g}"]].iloc[0]
        grid = a[["cap", "scale", "redistribute"]].to_numpy(dtype=float)
        f = profiles[r.stat]

        def rule(y, a=a, grid=grid):
            return cmds(y, profiles[a.stat][: len(y)], a.alpha, a.rho, grid)

        check_causal(y, rule)
        rank = operate(f, y, r.alpha, r.rho, g / 100.0, 0.0, 0.0)
        methods = dict(
            hybrid=split(y, f, r.alpha, r.rho, ref, c.alpha, c.rho, g / 100.0, int(cfg.periods)),
            blend=(1 - p) * base + p * rank,
            continuous=rule(y),
        )
        outcomes = {}
        for name, cmd in methods.items():
            z = performance(y, cmd)
            outcomes[name] = dict(hit=hit(z, g), reduction=z, utility=z + cfg.weight * hit(z, g))
        panels = {"full": np.ones(len(m), bool)}
        if domain == "nhs":
            panels["acute"] = m.acute.to_numpy()
        for sample, mask in panels.items():
            for name in ("blend", "continuous"):
                data = {
                    k: {metric: z[mask] for metric, z in outcomes[v].items()}
                    for k, v in [("history", name), ("hybrid", "hybrid")]
                }
                tab = summarize(m[mask], data).query('method=="hybrid"').copy()
                tab["ref"] = name
                tab["ref_mean"] = tab["mean"] - tab["diff"]
                tab["domain"], tab["sample"], tab["target"] = domain, sample, g
                tab["weight"] = cfg.weight
                result.append(tab)
    res = pd.concat(result, ignore_index=True)
    prev = pd.read_csv(HERE / f"hybrid_test_{domain}.csv").query('ref=="rolling"')
    keys = ["sample", "target", "metric"]
    merged = res.merge(prev, on=keys, validate="many_to_one")
    np.testing.assert_allclose(merged.mean_x, merged.mean_y, atol=1e-9, rtol=0.0)
    res.to_csv(HERE / f"alternatives_test_{domain}.csv", mode="x", index=False)
    print(
        domain,
        res.query('metric=="utility"')[
            ["sample", "target", "ref", "mean", "ref_mean", "diff", "low", "high"]
        ]
        .round(2)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    {"validation": validate, "test": test}[sys.argv[2]](sys.argv[1])
