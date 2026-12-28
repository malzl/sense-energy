"""Small examples for origin timing, the score and the finite-grid bound."""

import itertools

import numpy as np
from attainability import floors, metrics
from paired import blocks, grid, targets
from score_resolution import crps, fpt_ppf


def test_targets():
    x = np.array([[0, 1, 1, 1], [4, 2, 1, 4.0]])
    t = targets(x, np.array([1.0, 2.0]))
    np.testing.assert_array_equal(t, [[1, 1, 0, 1.25], [4, 3, 0.5, 0.25]])
    np.testing.assert_array_equal(targets(x[:, None], np.array([1.0, 2.0]))[:, 0], t)


def test_alignment():
    from paired import daily_lead

    for gap, expected in [(0, 1), (1, 2), (8, 2), (24, 2), (25, 3)]:
        assert daily_lead(24, gap) == expected
        assert gap + (-gap) % 24 + 24 == 24 * expected
    x = np.arange(3 * 24.0)[None]
    tau = np.array([50.0])
    # Eight steps intervene, so 16 observations of the last calendar day have already arrived.
    daily, n = blocks(x, 24, 8, tau)
    assert n[0] == 2
    np.testing.assert_array_equal(daily[:, 0], [[31.0, 55.0]])
    assert daily[0, 1, -1] == 1 and np.isclose(daily[0, 2, -1], 5 / 24)
    daily0, n0 = blocks(x, 24, 0, tau)
    assert n0[0] == 3
    assert daily0[0, 0, -1] == 71
    x[0, 37] = np.nan
    missing, n1 = blocks(x, 24, 8, tau)
    assert n1[0] == 1 and np.isnan(missing[0, :, -1]).all()


def test_quantiles_and_crps():
    p = np.linspace(0.05, 0.95, 10)
    q = np.array([p[::-1]])
    x = grid(q, p, 32)
    assert x.min() == 0.05 and x.max() == 0.95
    y = np.array([0.6])
    ref = np.abs(x - y[:, None]).mean() - np.abs(x[:, :, None] - x[:, None, :]).mean() / 2
    np.testing.assert_allclose(crps(x, y), [ref])
    u = np.array([[0.2, 0.1, 0.8, 1], [0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(fpt_ppf(u, 4), [[0.25, 0.75, 0.75, 1], [1.25] * 4])


def test_floor_bound():
    # Exhaust every assignment, including ties. Each rank minimum may require a different assignment.
    rng = np.random.default_rng(16)
    for m, h in [(3, 4), (2, 5), (4, 3)]:
        perm = np.array(list(itertools.permutations(range(m))))
        tails = np.array(list(itertools.product(perm, repeat=h - 1)))
        order = np.concatenate([np.broadcast_to(np.arange(m), (len(tails), 1, m)), tails], axis=1)
        for _ in range(10):
            z = np.sort(rng.integers(8, size=(h, m)).astype(float), 1)
            allv = np.take_along_axis(np.broadcast_to(z, order.shape), order, axis=2)
            v = np.sort(np.abs(np.diff(allv, axis=1)).max(1), 1)
            lb = floors(z[None])[0]
            np.testing.assert_allclose(lb, v.min(0), atol=6e-7)
            query = np.sort(rng.uniform(0, 5, m))
            truth = rng.uniform(0, 5)
            res = metrics(z[None], allv[:1].transpose(0, 2, 1), query[None], np.array([truth]))
            empirical = crps(v, np.full(len(v), truth))
            assert res["min_realised_crps"][0] <= empirical.min() + 1e-8
            risk = np.mean([crps(v, np.full(len(v), y)) for y in query], axis=0)
            entropy = 0.5 * np.abs(query[:, None] - query[None, :]).mean()
            assert res["min_cdf_loss"][0] <= risk.min() - entropy + 1e-8


def test_daily_forecast_uses_target_day(monkeypatch):
    """The incomplete issue day needs a forecast step, although it is not scored."""
    import functional

    calls = []

    def forecast_step(_model, _engine, lev, x, lead):
        calls.append((x.shape, lead))
        # The index of the prediction is its returned peak forecast.
        return np.broadcast_to(
            np.arange(1, lead + 1)[None, None, :, None], (*x.shape[:2], lead, len(lev))
        )

    monkeypatch.setattr(functional, "forward", forecast_step)
    for h, gap in ((48, 16), (24, 8), (24, 0), (288, 0)):
        calls.clear()
        ctx = np.arange(170 * h)[None]
        out = functional.block_forecasts(None, "test", [0.25, 0.75], ctx, h, gap, np.array([3.0]))
        expected = 2 if gap else 1
        n = 169 if gap else 170
        assert calls == [((4, 1, n), expected), ((1, 5, n), expected)]
        for field in ("block", "block_group"):
            np.testing.assert_array_equal(out[field][0, 0], [expected, expected])
        assert out["daily_lead"] == expected
