"""Verify the integrated utility and all selections without case data."""

import sys

from derating import EXPECTED, GRID, MINIMUM, score, search
from robust import HERE, TARGETS, np, pd, selected, survivor, tuned

# isort: split
from scipy.integrate import quad


def synthetic():
    rng = np.random.default_rng(413)
    y = rng.uniform(0.25, 1.5, (75, 48)).round(2)
    a = np.clip(rng.uniform(-0.02, 0.08, (75, 48)), 0.0, 0.20)
    # Include 48 tied peaks, all-zero profiles, and a single load below target.
    y[0] = 1.0
    a[0] = 0.8 / 48
    y[1] = 0.0
    y[2] = 0.0
    y[2, 0] = 0.01
    a[2, 0] = 0.15
    y[3] = 0.0
    y[3, 0] = 0.30
    a[3, 0] = 0.05
    y[4] = 1.0
    a[4] = 0.0
    a[5:10] = a[5:10].round(2)
    out = score(y, a)
    np.testing.assert_allclose(out[:, 2], [1, 0, 0, 0], atol=1.0e-10)
    np.testing.assert_allclose(out[:, 3], [4.75, 100, 0, 0], atol=1.0e-10)
    np.testing.assert_allclose(
        out[0, 0], 100 * 0.8 / 48 * (MINIMUM + (1.0 - MINIMUM) / 49), atol=1.0e-10
    )
    for k, target in enumerate(TARGETS):
        np.testing.assert_allclose(out[1 + k], survivor(y, a, target / 100.0), atol=1e-8, rtol=0.0)
    for j in range(len(y)):
        peak = y[j].max()
        upper = peak - y[j] + a[j]
        lower = peak - y[j] + MINIMUM * a[j]
        top = min(np.min(upper), peak)
        if top == 0.0:
            assert out[0, j] == 0.0
            continue

        def survival(x, lo=lower, hi=upper):
            active = hi > lo
            return np.prod(np.clip((hi[active] - x) / (hi[active] - lo[active]), 0.0, 1.0))

        val = quad(survival, 0.0, top, points=np.unique(lower[lower < top]))[0]
        np.testing.assert_allclose(100 * val, out[0, j], atol=1.0e-9, rtol=0.0)
    f = y * rng.uniform(0.5, 1.5, y.shape)
    weights = np.full(len(y), 1.0 / len(y))
    grid = GRID[::10]
    fast = search(y, f, 0.75, 0.9, grid, weights)
    for j, (cap, scale, reallocate) in enumerate(grid):
        cfg = pd.Series(
            dict(cap=cap, scale=scale, redistribute=reallocate, alpha=0.75, rho=0.9, stat="mean")
        )
        cmd = tuned(y, dict(mean=f), cfg)
        np.testing.assert_allclose(fast[j], score(y, cmd) @ weights, atol=1.0e-9, rtol=0.0)
    assert EXPECTED == 0.95
    print("Integrated survival, exact means, limits and grid checks passed.", flush=True)


def check(name):
    training = "nhs" if name == "nhs" else "electricity"
    results = pd.read_csv(HERE / f"derating_test_{name}.csv")
    margins = pd.read_csv(HERE / f"derating_margins_{name}.csv")
    cv = pd.read_csv(HERE / f"derating_continuous_{training}.csv")
    h = pd.read_csv(HERE / f"derating_policy_{training}.csv")
    weight = selected("hybrid", training).set_index("target").weight
    assert len(cv) == 34 * len(GRID)
    for g in TARGETS:
        u = cv.reduction + weight.loc[g] * cv[f"hit_{g}"]
        np.testing.assert_allclose(u.max(), u[cv[f"selected_{g}"]].item(), atol=1.0e-10, rtol=0.0)
        for _, s in h[h.target == g].groupby("method"):
            assert s[s.chosen].utility.item() == s.utility.max()
    assert (results.low <= results.high).all()
    np.testing.assert_allclose(
        results["mean"] - results["diff"], results.ref_mean, atol=1.0e-9, rtol=0.0
    )
    np.testing.assert_allclose(margins.below - margins.above, margins.near, atol=1.0e-9, rtol=0.0)
    n = {"nhs": 21240, "electricity": 23232, "additional": 94017, "entsoe": 120}
    assert (n[name] == results[results["sample"] == "full"].N).all()
    if name in ("nhs", "electricity"):
        original = pd.read_csv(HERE / f"hybrid_test_{name}.csv")
        x = margins.query('method=="original" and margin==0.01')
        for metric in ("hit", "reduction"):
            y = original[(original.metric == metric) & (original.ref == "rolling")]
            d = x.merge(y, on=["target", "sample"], validate="one_to_one")
            key = "deterministic_hit" if metric == "hit" else "deterministic_mean"
            np.testing.assert_allclose(d[key], d["mean"], atol=1.0e-9, rtol=0.0)
    print(name, "aggregate checks passed", flush=True)


if __name__ == "__main__":
    synthetic()
    for name in sys.argv[1:]:
        check(name)
