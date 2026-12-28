"""Information sets, assignments and target alignment on synthetic rows."""

import numpy as np

import forecast_transfer as ft


def test_time_alignment():
    rng = np.random.default_rng(42)
    v = rng.uniform(size=(64, 399)).astype("f")
    ids = np.arange(64)
    sampled = rng.integers(0, 337, size=len(ids))
    sampled[:2] = [0, 336]
    uniform = 335 + ids % 17
    for arm in ft.ARMS:
        inputs = ft.generate(v, (ids, sampled, uniform), arm, "cpu")
        x, y = [z.numpy() for z in inputs[:2]]
        for k, pos in enumerate(inputs[4]):
            assert np.array_equal(x[k, np.isfinite(x[k])], v[k, :pos])
            if arm in ft.ALIGNED:
                assert np.isnan(x[k, pos:]).all()
                assert np.array_equal(y[k, :48], v[k, 351:])
            elif arm in ("native", "all_leads"):
                assert np.array_equal(y[k, :63], v[k, pos : pos + 63]) and np.isnan(
                    y[k, 63]
                )
            else:
                assert np.isnan(x[k, : len(x[k]) - pos]).all()
                assert np.array_equal(y[k, 351 - pos : 399 - pos], v[k, 351:])
                assert (
                    np.isnan(y[k, : 351 - pos]).all()
                    and np.isnan(y[k, 399 - pos :]).all()
                )
            assert np.isfinite(y[k]).sum() == (
                63 if arm in ("native", "all_leads") else 48
            )
        assert np.isin([336, 351], ft.assessment(arm)).all()


def test_rotations():
    for n in (993, 1200):
        splits = set()
        for r in range(ft.REPEATS):
            masks = np.stack([ft.design(n, r, f)[:3] for f in range(5)])
            assert (masks.sum(1) == 1).all()
            assert (masks.sum(0) == np.array([3, 1, 1])[:, None]).all()
            splits.add(masks.tobytes())
        assert len(splits) == 4
