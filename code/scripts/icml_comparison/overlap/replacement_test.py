"""Small sample checks for the random-crop replacement contrast."""

import itertools

import numpy as np
from local_effect import counts, estimator
from sampling import GAP, WINDOW, C, H, blocks


def test_replacement_identity():
    # Three equiprobable training observations, two independent runs with two slots each.
    # This artificial loss has both interactions and an order effect.
    crops = np.asarray(list(itertools.product(range(3), repeat=2)))
    x, y = crops.T
    loss = x * x + 2 * y + x * y
    direct = np.mean(
        [loss[crops[:, k] == 0].mean() - loss[crops[:, k] == 2].mean() for k in (0, 1)]
    )
    obs = np.stack([(crops == 0).sum(1), (crops == 2).sum(1)], axis=1)
    mu = np.full((2, 1), 2 / 3)
    estimates = []
    for i, j in itertools.product(range(len(obs)), repeat=2):
        effect, ok = estimator(loss[[i, j], None].astype(float), obs[[i, j], :, None], mu, 0)
        assert ok[0]
        estimates.append(effect.mean())
    np.testing.assert_allclose(np.mean(estimates), direct)


def test_crop_counts():
    n = WINDOW + C
    d = dict(
        day=np.array([9, 300, 400, 676]),
        j=np.array([0, 1, 1, 0]),
        fold=np.array([0, 1]),
        good=np.ones((2, n), bool),
        ends=[0, n],
    )
    d["good"][:, ::12] = False
    estimates = counts(d, 1, 21)
    for i, j in enumerate(d["j"]):
        day = d["day"][i] * 48

        def direct(origins, day=day):
            any_label = (origins < day + 48) & (origins + H > day)
            entire = (origins <= day) & (origins + H >= day + 48)
            context = (origins > day) & (origins - C < day + 48)
            return np.array(
                [
                    a.sum()
                    for a in [
                        any_label,
                        entire,
                        origins == day - GAP,
                        any_label & ~entire,
                        context & ~any_label,
                        ~(context | any_label),
                    ]
                ]
            )

        possible = np.flatnonzero(d["good"][j, C : n - H + 1]) + C
        frames = list(blocks(d, j, 1, 21))
        for dose, (actual, expected) in estimates.items():
            origins = np.concatenate([b for a, b in frames[:dose]])
            np.testing.assert_array_equal(actual[:, i], direct(origins))
            np.testing.assert_allclose(
                expected[:, i], direct(possible) * len(origins) / len(possible)
            )


def test_date_reassignment():
    from local_effect import partition
    from replacement_check import lookup

    day = np.array([5, 6, 9, 13])
    starts = np.arange(172, 636, 2)
    a, b, c, partial, e = [
        (starts[None] >= u[:, None]) & (starts[None] < v[:, None]) for u, v in partition(day)
    ]
    m = np.stack([a, b, c, partial & ~b, e, ~(a | e)])
    mu = m.mean(axis=2) * 21.0
    weights = np.array([0.5, -1.0, -0.7, -0.3])
    s = lookup(starts, day, weights, mu)
    for k, out in enumerate(s):
        keep = mu[k] > 0
        exp = (
            np.zeros(len(starts))
            if not keep.any()
            else (
                weights[keep, None]
                * (m[k, keep] / mu[k, keep, None] - m[-1, keep] / mu[-1, keep, None])
            ).mean(0)
        )
        np.testing.assert_allclose(out, exp, atol=1.0e-10)
        np.testing.assert_allclose(out.mean(), 0.0, atol=1.0e-10)
