"""Optimise receding controls on the original validation days for exact target hits."""

import sys

from controls import HERE, equal, inputs, njit, np, pd, performance

TARGETS = (2, 5, 10)
GUARD = 0.005


@njit
def operate(profile, y, a, rho, g, scale, extra):
    n, t = y.shape
    out = np.zeros_like(y)
    for j in range(n):
        tank = 0.8
        ranked = np.empty(t)
        for i in range(t):
            if tank <= 1.0e-12:
                break
            shift = 0.0 if i == 0 else a * (y[j, i - 1] - profile[j, i - 1])
            current = max(0.0, profile[j, i] + shift)
            count = 0
            rank = 0
            for s in range(i, t):
                level = max(0.0, profile[j, s] + shift)
                rank += int(level > current)
                if scale > 0.0:
                    k = count
                    while k > 0 and ranked[k - 1] < level:
                        ranked[k] = ranked[k - 1]
                        k -= 1
                    ranked[k] = level
                    count += 1
                shift *= rho
            cap = min(0.2, g + extra)
            if scale == 0:
                # Cover as many of the highest forecast slots as possible,
                # breaking ties in favour of earlier slots.
                amount = min(tank, cap) if rank < int(tank / cap + 1e-10) else 0.0
            else:
                level = max(0.0, ranked[0] - 0.2)
                total = 0.0
                for k in range(count):
                    total += ranked[k]
                    level = max(level, (total - scale * tank) / (k + 1))
                amount = max(0.0, min(cap, tank, current - level))
            out[j, i] = amount
            tank -= amount
    return out


def hit(v, g):
    return 100.0 * (v >= g - 1.0e-8)


def validate(domain):
    _, val, _, _ = inputs(domain)
    m, p, y = val()
    rows = []
    for stat, f in [("mean", p.mean(1)), ("median", np.median(p, axis=1))]:
        for alpha, rho in [(0.0, 0.0)] + [
            (a, r) for a in (0.25, 0.5, 0.75, 1.0) for r in (0.0, 0.6, 0.9, 0.98)
        ]:
            for g in TARGETS:
                for scale, extra in [
                    (0.0, 0.0),
                    (0.70, 0.0),
                    (1.0, 0.0),
                    (1.3, 0.0),
                    (1.0, GUARD),
                    (1.0, 0.2),
                ]:
                    actions = operate(f, y, alpha, rho, g / 100.0, scale, extra)
                    reduction = performance(y, actions)
                    rows.append(
                        dict(
                            target=g,
                            stat=stat,
                            alpha=alpha,
                            rho=rho,
                            scale=scale,
                            extra=extra,
                            cases=len(m),
                            success=equal(m, hit(reduction, g)),
                            mean=equal(m, reduction),
                        )
                    )
        print(domain, stat, flush=True)
    table = pd.DataFrame(rows)
    table["chosen"] = False
    table.loc[table.groupby("target")["success"].idxmax(), "chosen"] = True
    table.to_csv(HERE / f"success_control_validation_{domain}.csv", mode="x", index=False)
    print(domain, table[table.chosen].to_string(index=False), flush=True)


if __name__ == "__main__":
    validate(sys.argv[1])
