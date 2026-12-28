"""Accuracy by forecast origin on made-up losses with a known answer."""

import numpy as np
import pytest
import skill_curves as S


@pytest.fixture
def losses():
    """Five draws and 17 origins. Each arm loses accuracy and optimism in proportion to the distance from its training origin."""
    away = {a: np.abs(np.arange(17) - own)[None].repeat(5, 0) for a, own in S.ARMS.items()}
    later = {a: 10 * (1 + 0.01 * d) for a, d in away.items()} | {"uniform": np.full((5, 17), 10.0)}
    held = {a: np.full((5, 17), 8.0) for a in S.ARMS} | {"uniform": np.full((5, 17), 8.0)}
    inside = {a: 8 - (2 - 0.1 * d) for a, d in away.items()} | {"uniform": np.full((5, 17), 7.0)}
    return held, inside, later, np.full((5, 17), 20.0)


def test_excess_grows_with_the_distance(losses):
    out = S.curves(*losses)
    for arm, own in S.ARMS.items():
        np.testing.assert_allclose(out[arm]["excess_later"], np.abs(np.arange(17) - own)[None].repeat(5, 0))
        np.testing.assert_allclose(out[arm]["excess_later"][:, own], 0, atol=1e-12)
        np.testing.assert_allclose(out[arm]["link"], -1)  # accuracy falls exactly as optimism does
        np.testing.assert_allclose(out[arm]["far"], 15)  # from 16:30 to midnight or back
        np.testing.assert_allclose(out[arm]["peak"], 15 if arm == "incumbent" else 16)  # 16:00 lies one origin beyond 16:30
        np.testing.assert_allclose(out[arm]["gain_later"][:, own], 50)
        np.testing.assert_allclose(out[arm]["excess_held"], 0, atol=1e-12)


def test_link_is_a_correlation():
    a = np.random.default_rng(3).normal(size=(4, 17))
    b = np.random.default_rng(4).normal(size=(4, 17))
    np.testing.assert_allclose(S.link(a, b), [np.corrcoef(x, y)[0, 1] for x, y in zip(a, b, strict=True)])
