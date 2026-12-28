"""Small independent checks of geometry, scoring and masking."""

import forecast as s
import numpy as np


def verify():
    events = np.arange(4096)[:, None] >> np.arange(12) & 1
    quiet = np.stack([events[:, a:b].sum(1) == 0 for a, b in s.windows], 1)
    rng = np.random.default_rng(413)
    # Any path gives the right interval probabilities from its consecutive edges.
    edges = np.zeros((len(events), len(s.i)))
    for k, path in enumerate(events):
        nodes = np.r_[0, np.flatnonzero(path) + 1, 13]
        edges[k] = np.isin(14 * s.i + s.j, 14 * nodes[:-1] + nodes[1:])
    np.testing.assert_array_equal(edges @ s.A.T, quiet)
    # Exact recovery for first-order Markov data.
    p = rng.uniform(0.05, 0.95, (12, 2))
    masses = np.where(
        events,
        p[np.arange(12), np.c_[np.zeros(len(events), int), events[:, :-1]]],
        1 - p[np.arange(12), np.c_[np.zeros(len(events), int), events[:, :-1]]],
    ).prod(1)
    np.testing.assert_allclose(masses.sum(), 1)
    f = (masses @ quiet)[None, :].astype("f")
    g = s.prior(f)
    np.testing.assert_allclose(g[0], masses @ edges, atol=2e-6)
    np.testing.assert_allclose(s.project(f, g, list(range(len(s.training)))), g, atol=2e-5)
    # CRPS via expected absolute distances.
    supp = np.sort(rng.normal(size=(8, 20)), 1)
    truth = rng.normal(size=(8, 1))
    w = rng.dirichlet(np.ones(20), 8)
    ref = (np.abs(supp - truth) * w).sum(1) - 0.5 * (
        np.abs(supp[:, None] - supp[:, :, None]) * w[:, None] * w[:, :, None]
    ).sum((1, 2))
    got = s.score_discrete({"a": w.cumsum(1)[:, :-1]}, supp, truth)
    np.testing.assert_allclose(got.a, ref)
    # No held-out query feeds inference. Changing it only changes direct scores.
    n = 21
    q = np.sort(rng.uniform(size=(n, len(s.windows), 25)), 2)
    h = rng.uniform(size=(n, 12))
    pit = rng.uniform(size=(n, 28, 12))
    levels = np.linspace(0.005, 0.995, 25)
    first, day = s.predict(q, h, pit, levels)
    q[:, -3:] += 1
    second, _ = s.predict(q, h, pit, levels)
    assert (first["Direct"] != second["Direct"]).any()
    assert first.drop(columns="Direct").equals(second.drop(columns="Direct"))
    q[:, -4] += 1
    third, day2 = s.predict(q, h, pit, levels)
    assert day.drop(columns="Direct").equals(day2.drop(columns="Direct"))
    assert (second["Flow without day"] == third["Flow without day"]).all()
    print("All checks passed.")


if __name__ == "__main__":
    verify()
