"""Recheck aggregate files and assignment invariants without access to hospital records."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from combine_paths import assign, crps, exact

ROOT = Path(__file__).parent


def verify_assignments():
    rng = np.random.default_rng(413)
    for n, h in [(4, 2), (7, 5), (16, 24), (28, 48), (64, 48)]:
        x = rng.normal(size=(10, n, h))
        q = np.sort(rng.normal(size=x.shape), axis=1)
        q[:4] = np.round(q[:4], 0)
        e = assign(x, q)

        def rough(a):
            return (np.diff(a - x, axis=-1) ** 2).sum((1, 2))

        def dis(a):
            return ((a - x) ** 2).sum((1, 2))

        for lam in [0.0, 1.0, 4.0, 16.0, 64.0]:
            b = exact(x, q, lam)
            assert np.all(rough(b) <= rough(e) + 1.0e-9)
            assert np.all(dis(b) >= dis(e) - 1.0e-9)
            assert np.all(dis(b) + lam * rough(b) <= dis(e) + lam * rough(e) + 1.0e-9)
            if lam == 0:
                np.testing.assert_array_equal(b, e)
            y = rng.normal(size=(10, h))
            np.testing.assert_allclose(crps(b, y), crps(e, y), atol=1.0e-10)
    # Verify the expected mixture CRPS against every half-sample for two components.
    x = rng.normal(size=(3, 4, 5))
    y = rng.normal(size=(3, 4, 5))
    obs = rng.normal(size=(3, 5))
    pair = list(itertools.combinations(range(4), 2))
    scores = np.mean(
        [
            crps(np.concatenate([x[:, a], y[:, b]], 1), obs)
            for a, b in itertools.product(pair, repeat=2)
        ],
        axis=0,
    )
    d = sum(np.abs(z - obs[:, None]).mean(1) - crps(z, obs) for z in [x, y])
    np.testing.assert_allclose(scores, crps(np.concatenate([x, y], 1), obs) + d / 12)
    print("Assignment inequalities and balanced mixture scores verified.")


def read(src, method, ref, metric="ramp"):
    df = pd.read_csv(ROOT / f"{src}_transfer.csv")
    d = df[(df.reference == ref) & (df.method == method) & (df.metric == metric)]
    assert len(d) == 1
    return d.iloc[0]


def check_tables():
    for src, counts in [("Public", (24, 2222, 16)), ("SENSE", (77, 1540, 28))]:
        for suffix, method, ref in [
            ("", "Exact", "PathFM ranks"),
            ("_stress", "Exact 4", "Ranks"),
            ("_suppliers", "Base full exact", "Base full ranks"),
            ("_tails", "Full exact", "Full ranks"),
            ("_pool", "Assignment", "Ranks"),
        ]:
            s = read(src + suffix, method, ref)
            assert (s.units, s.cases, s.draws) == counts
            np.testing.assert_allclose(s.gain, read(src, "Exact", "PathFM ranks").gain, atol=1e-5)
        for k in ["Exact", "Dual ranks", "Gaussian ranks", "Historical ranks"]:
            assert read(src, k, "PathFM ranks", "step").gain == 0
        assert read(src, "Swapped", "PathFM", "step").gain == 0
        for model in ["Base full", "Base 13", "Base trimmed"]:
            assert read(src + "_suppliers", model + " exact", model + " ranks", "step").gain == 0
        a = pd.read_csv(ROOT / f"{src}_results.csv")
        b = a[
            (a.variant == "Full")
            & (a.matched == False)
            & (a.history == 8)
            & (a.metric == "combined")
        ]
        assert all(b.cases == (2222 if src == "Public" else 21240))
        print(src, "main, transfer, sensitivity, tail and mixture contrasts verified.")
    for f in ROOT.glob("public*transfer_raw.csv"):
        table = pd.read_csv(f)
        summary = pd.read_csv(ROOT / (f.name.replace("public", "Public").replace("_raw", "")))
        assert table.family.nunique() == 18 and table.name.nunique() == 24
        for metric, df in summary[summary.reference == "PathFM"].groupby("metric"):
            v = table.pivot(index="name", columns="method", values=metric)
            score = np.log(v.clip(lower=1.0e-12)).mean(0)
            ratio = 100 * (1 - np.exp(score - score["PathFM"]))
            np.testing.assert_allclose(ratio.loc[df.method].values, df.gain, atol=2.0e-5)
        print(f.name, "verified against public task scores.")


if __name__ == "__main__":
    verify_assignments()
    check_tables()
