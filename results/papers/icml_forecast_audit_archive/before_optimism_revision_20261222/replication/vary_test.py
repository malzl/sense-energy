"""Verify the composition of the training mix and the timing of every example."""

import numpy as np
from vary import sample, trainmask


def synthetic():
    # The thousands encode the audit window index. The last three
    # digits encode its position. Background targets are all below 10000.
    seq = np.arange(600, dtype=np.float32)
    bank = (seq[None], np.zeros(200, int), np.arange(200))
    date = np.arange(40, dtype=np.float32).reshape(20, 2)
    raw = 10000 + 1000 * date[..., None] + seq[:399]
    bits = np.arange(20) % 2
    mask = trainmask(len(bits), 11)
    return bank, raw, bits, mask


def test_alignment():
    bank, raw, bits, mask = synthetic()
    for epoch in (1, 2):
        for varied in (False, True):
            c, y, s, g = sample(bank, raw, bits, mask, 11, epoch, varied)
            assigned = y[:, 0, 0] > 9999
            assert np.array_equal(assigned, y[:, 1, 0] > 9999)
            assert assigned.sum() == mask.sum() == len(assigned) // 10
            assert set(g[:, 0]) == set(range(8, 16))
            assert set(g[:, 1]) == set(range(8))
            assert np.all(np.diff(y, axis=2) == 1)
            assert np.all(c[:, :, -1] == y[:, :, 0] - 1 - g)
            h = np.isfinite(c).sum(2) - 15 + g
            assert np.all((h >= 96) & (h <= 336))
            assert np.allclose(s, np.sqrt((h**2 - 1) / 12))
            for history, target, gap in zip(
                c.reshape(-1, 351), y[:, :, 0].ravel(), g.ravel(), strict=True
            ):
                finite = history[np.isfinite(history)]
                end = target - gap
                np.testing.assert_array_equal(finite, np.arange(end - len(finite), end))
            if not varied:
                assert np.all(h[assigned] == 336)
                assert np.all(g[assigned] == [15, 0])
            else:
                assert np.ptp(h[assigned]) > 0
            dates = (y[assigned, :, 0].astype(int) - 10000) // 1000
            pairs = dates[:, 0] // 2
            assert np.array_equal(np.sort(pairs), np.flatnonzero(mask))
            assert np.array_equal(dates[:, 0] % 2, bits[pairs])
            assert np.array_equal(dates[:, 1], dates[:, 0] ^ 1)


def test_matched_schedules():
    bank, raw, bits, mask = synthetic()
    c, y, s, g = sample(bank, raw, bits, mask, 11, 1, True)
    a = y[:, 0, 0] > 9999
    flipped = sample(bank, raw, 1 - bits, mask, 11, 1, True)
    fixed = sample(bank, raw, bits, mask, 11, 1, False)
    withheld = sample(bank, raw, bits ^ (~mask), mask, 11, 1, True)
    for k, arr in enumerate((c, y, s, g)):
        np.testing.assert_equal(arr[~a], flipped[k][~a])
        np.testing.assert_equal(arr[~a], fixed[k][~a])
        np.testing.assert_equal(arr, withheld[k])
    np.testing.assert_equal(y[a], flipped[1][a, ::-1])
    np.testing.assert_equal(s[a], flipped[2][a, ::-1])
    np.testing.assert_equal(g, flipped[3])
    np.testing.assert_equal(y, fixed[1])
    later = sample(bank, raw, bits, mask, 11, 2, True)
    assert not np.array_equal(np.sort(y[:, 0, 0]), np.sort(later[1][:, 0, 0]))
