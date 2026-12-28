"""Independent checks for the alignment of the two Chronos-2 tasks."""

from types import SimpleNamespace
import numpy as np
import torch
from modern import setup, output


class Indexed:
    def __call__(self, context, num_output_patches, group_ids):
        assert num_output_patches == 4
        torch.testing.assert_close(group_ids, torch.arange(len(context)))
        t = torch.arange(64)
        q = torch.arange(21)[:, None]
        return SimpleNamespace(quantile_preds=(100 * q + t)[None].repeat(len(context), 1, 1))


def test_quantiles_and_offsets():
    idx = torch.tensor([0, 15, 0, 15])
    result = output(Indexed(), torch.zeros(4, 351), idx)
    for i, offset in enumerate(idx):
        for j in range(9):
            torch.testing.assert_close(
                result[i, :, j], 200 * (j + 1) + torch.arange(48, dtype=torch.float) + offset
            )


def test_histories_and_targets():
    raw = np.arange(399 * 6, dtype=np.float32).reshape(3, 2, 399)
    early = np.array([[False, True], [True, True], [True, False]])
    x, ix, y, scale = setup(raw, early)
    np.testing.assert_array_equal(y, raw[:, :, 351:])
    for d in np.ndindex(early.shape):
        gap = 15 if early[d] else 0
        assert np.isnan(x[d][:gap]).all()
        np.testing.assert_array_equal(x[d][gap:], raw[d][: 351 - gap])
        assert ix[d] == gap and x[d][-1] + 1 + gap == y[d][0]
        np.testing.assert_allclose(scale[d], np.std(raw[d][: 351 - gap]), rtol=1.0e-6)
    perturbed = raw.copy()
    perturbed[early, 336:351] = -1.0e4
    perturbed[:, :, 351:] = 1.0e5
    new_x, _, _, new_scale = setup(perturbed, early)
    np.testing.assert_array_equal(new_x, x)
    np.testing.assert_array_equal(new_scale, scale)
