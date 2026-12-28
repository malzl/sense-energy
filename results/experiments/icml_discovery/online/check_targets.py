"""Independent numerical checks of the objective-specific controllers."""

import sys

from alternatives import GRID, action
from controls import HERE, B, P, np, pd
from hybrid import split
from success_controls import TARGETS


def root(z, energy, cap, redistribute):
    lo = 0.0 if redistribute else max(0.0, max(z) - cap)
    hi = max(z)
    for _ in range(52):
        level = (lo + hi) / 2
        if np.clip(z - level, 0.0, cap).sum() > energy + 1e-14:
            lo = level
        else:
            hi = level
    return hi


def synthetic():
    rng = np.random.default_rng(413)
    for i in range(1000):
        n = rng.integers(1, 49)
        z = rng.uniform(0.0, 2.0, n)
        if i % 2:
            z = z.round(1)
        tank = rng.uniform(0.0, B)
        cap, scale, which = GRID[i % len(GRID)]
        if i % 4 == 0:
            tank = min(tank, cap / scale * rng.integers(1, 5))
        floor = root(z, scale * tank, cap, bool(which))
        expected = max(0.0, min(cap, tank, z[0] - floor))
        got = action(np.sort(z)[::-1], n, z[0], tank, cap, scale, bool(which))
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=1.0e-10)
    for target in TARGETS:
        g = target / 100.0
        for h in (0, 1, int(round(B / g)) // 2, int(round(B / g))):
            a, c, y = rng.uniform(0.0, 2.0, (3, 48)).round(1)
            prev = np.r_[0.0, (y - a)[:-1]]
            err = np.r_[0.0, (y - c)[:-1]]
            quota = h
            free = B - g * quota
            output = []
            for i in range(48):
                d = np.arange(48 - i)
                r = np.maximum(0.0, a[i:] + 0.75 * prev[i] * 0.9**d)
                f = np.maximum(0.0, c[i:] + 0.5 * err[i] * 0.6**d)
                floor = np.zeros_like(f)
                floor[np.argsort(-r, kind="stable")[:quota]] = g
                remaining = np.maximum(0.0, f - floor)
                level = max(0.0, max(f) - P, root(remaining, free, 2.0, True))
                extra = max(0.0, min(P - floor[0], free, remaining[0] - level))
                output.append(floor[0] + extra)
                free -= extra
                quota -= int(floor[0] > 0)
            assert quota == 0 and sum(output) <= B + 1e-10
            got = split(y[None], a[None], 0.75, 0.9, c[None], 0.5, 0.6, g, h)[0]
            np.testing.assert_allclose(got, output, rtol=0.0, atol=1.0e-10)
    print("Bisection, ranking, power and energy checks passed.")


def check(domain):
    def read(name):
        return pd.read_csv(HERE / f"{name}_{domain}.csv")

    hybrid = read("hybrid_test")
    alt = read("alternatives_test")
    main = read("success_test")
    fixed = read("success_margin")
    selected = read("hybrid_validation")
    test = pd.concat([hybrid, alt], ignore_index=True)
    for frame in [test, main, fixed]:
        assert frame[["low", "high", "diff", "mean", "ref_mean"]].notna().all().all()
        assert (frame.low <= frame.high).all()
        np.testing.assert_allclose(
            frame["mean"] - frame.ref_mean, frame["diff"], atol=1.0e-10, rtol=0.0
        )
    for (sample, g), group in test.groupby(["sample", "target"]):

        def row(ref, key, group=group):
            return group[(group.ref == ref) & (group.metric == key)].iloc[0]

        for ref in ("rolling", "rank", "mixture", "continuous", "blend"):
            a, b, u = (row(ref, key) for key in ["reduction", "hit", "utility"])
            np.testing.assert_allclose(
                a.ref_mean + b.ref_mean * u.weight, u.ref_mean, atol=1.0e-9, rtol=0.0
            )
            np.testing.assert_allclose(
                a["mean"] + b["mean"] * u.weight, u["mean"], atol=1.0e-9, rtol=0.0
            )
        rank = row("rank", "hit")
        main_rank = (
            main[(main["sample"] == sample) & (main.target == g)]
            .query('method=="receding" and ref=="prior" and metric=="hit"')
            .iloc[0]
        )
        np.testing.assert_allclose(rank.ref_mean, main_rank["mean"], atol=1.0e-10, rtol=0.0)
        f = (
            fixed[(fixed["sample"] == sample) & (fixed.target == g)]
            .query('not reserve and delivery==1 and metric=="hit" and ref=="rolling"')
            .iloc[0]
        )
        np.testing.assert_allclose(rank.ref_mean, f["mean"], atol=1.0e-10, rtol=0.0)
        sel = selected[(selected.target == g) & selected.chosen].iloc[0]
        raw = selected[selected.target == g]
        np.testing.assert_allclose(raw.utility.iloc[0], raw.utility.iloc[-1])
        np.testing.assert_allclose(sel.utility, raw.utility.max())
        assert sel.periods == rank.periods
    print(domain, "objective, mixture and aggregate checks passed.")


if __name__ == "__main__":
    synthetic()
    for arg in sys.argv[1:]:
        check(arg)
