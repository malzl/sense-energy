"""Check both issue times using synthetic data and the original library sampler."""

import numpy as np
from chronos.chronos2.dataset import Chronos2Dataset
from issue_lora import records


def test_only_admissible_split():
    raw = np.arange(6 * 399, dtype="f").reshape(3, 2, 399)
    early = np.array([[True, True], [False, True], [True, False]])
    a = records(raw, early)
    x = raw.reshape(-1, 399)
    shifts = early.ravel()
    ds = Chronos2Dataset(
        a[:, None, :], context_length=2048, prediction_length=63, batch_size=len(x),
        min_past=351, output_patch_size=16, mode="train",
    )
    sampled = ds._build_batch(list(range(len(x))))
    history = sampled["context"].numpy()
    y = sampled["future_target"].numpy()
    assert history.shape == (len(x), 351)
    assert y.shape == (len(x), 63)
    np.testing.assert_array_equal(history[shifts, 15:], x[shifts, :336])
    np.testing.assert_array_equal(history[~shifts], x[~shifts, :351])
    np.testing.assert_array_equal(y[shifts, 15:], x[shifts, -48:])
    np.testing.assert_array_equal(y[~shifts, :48], x[~shifts, -48:])
    assert np.isnan(history[shifts, :15]).all()
    assert np.isnan(y[shifts, :15]).all() and np.isnan(y[~shifts, -15:]).all()
    np.testing.assert_array_equal(sampled["group_ids"].numpy(), np.arange(len(x)))
    alternative = raw.copy()
    alternative[early, 336:351] = -9999
    np.testing.assert_array_equal(a, records(alternative, early))
