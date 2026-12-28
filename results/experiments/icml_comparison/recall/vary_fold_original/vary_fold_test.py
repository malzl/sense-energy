"""Small deterministic tests without observations or model weights."""

import numpy as np
from vary_fold import FOLDS, fold, sample
from vary_fold_scores import combine, rates


def synthetic():
    # Earlier records stay below 1000. Thousands identify an audit date.
    x = np.arange(700, dtype=np.float32)
    bank = (x[None], np.zeros(300, int), np.arange(300))
    ids = np.arange(42, dtype=np.float32).reshape(21, 2)
    raw = (ids[:, :, None] + 1) * 1000 + x[:399]
    bits = np.arange(len(raw)) % 2
    return bank, raw, bits


def test_exact_share_and_alignment():
    bank, raw, bit = synthetic()
    for seed in FOLDS:
        mask, tag = fold(len(raw), seed)
        for e in (1, 2):
            v = sample(bank, raw, bit, seed, e, "variable")
            f = sample(bank, raw, bit, seed, e, "fixed")
            u = sample(bank, raw, bit, seed, e, "undiluted")
            audit = f[:, 0, 351] > 1000
            assert np.array_equal(audit, f[:, 1, 351] > 1000)
            assert audit.sum() == mask.sum() == len(f) // 10
            np.testing.assert_equal(f[~audit], v[~audit])
            np.testing.assert_equal(f[audit], u)
            np.testing.assert_equal(v[:, :, 351:399], f[:, :, 351:399])
            np.testing.assert_equal(f[:, :, 400] >= 8, v[:, :, 400] >= 8)
            dates = u[:, :, 351].astype(int) // 1000 - 1
            pair = dates[:, 0] // 2
            assert np.array_equal(np.sort(pair), np.flatnonzero(mask))
            assert np.array_equal(dates[:, 1], dates[:, 0] ^ 1)
            assert np.array_equal(dates[:, 0] % 2, bit[pair])
            assert np.array_equal(u[:, 1, 400], 15 * (~tag[pair]))
            assert (u[:, 0, 400] == 15).all()
            assert np.array_equal(u[:, :, 351:399], raw[dates // 2, dates % 2, 351:])
            for array in (v, f):
                c = array[:, :, :351]
                y = array[:, :, 351:399]
                gap = array[:, :, 400]
                assert np.sum(gap >= 8) == 14 * mask.sum()
                assert np.max(gap) == 15 and np.min(gap) == 0
                assert np.array_equal(c[:, :, -1] + gap + 1, y[:, :, 0])
                assert (np.diff(y, axis=2) == 1).all()
                length = np.isfinite(c).sum(2) - 15 + gap
                assert (length >= 96).all() and (length <= 336).all()
                expected = np.sqrt((length * length - 1) / 12.0)
                assert np.allclose(expected, array[:, :, 399])
            # No training tensor may depend on the withheld outcomes or signs.
            replaced = raw.copy()
            replaced[~mask] = np.nan
            np.testing.assert_equal(v, sample(bank, replaced, bit ^ (~mask), seed, e, "variable"))


def test_each_date_enters_each_status_once():
    m = np.stack([fold(21, seed)[0] for seed in FOLDS])
    y = 1 + np.arange(5 * 21 * 2 * 2, dtype=float).reshape(5, 21, 2, 2)
    out = combine(y, m)
    assert np.all(m.sum(axis=0) == 4)
    for k, i in enumerate(out):
        j, d = divmod(k, 2)
        r = y[m[:, j], j, d].mean(0)
        w = y[~m[:, j], j, d].squeeze(0)
        np.testing.assert_equal(i, np.r_[r, w])
    expected = 100 * (out[:, 1].sum() / out[:, 0].sum() - out[:, 3].sum() / out[:, 2].sum())
    assert np.isclose(rates(out.mean(0))["distortion"], expected)
