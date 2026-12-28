"""Small deterministic tests without observations or model weights."""

import numpy as np
from vary_fold import FOLDS, PASSES, fname, fold, sample
from vary_fold_scores import add_contrasts, combine, leaveout, rates
from vary_fold_verify import audit_exposure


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
        for e in range(1, max(PASSES) + 1):
            v = sample(bank, raw, bit, seed, e, "variable")
            f = sample(bank, raw, bit, seed, e, "fixed")
            u = sample(bank, raw, bit, seed, e, "undiluted")
            audit = f[:, 0, 351] > 1000
            assert np.array_equal(audit, f[:, 1, 351] > 1000)
            assert audit.sum() == mask.sum() == len(f) // 10
            np.testing.assert_equal(f[~audit], v[~audit])
            np.testing.assert_equal(f[audit], u)
            v_alone = sample(bank, raw, bit, seed, e, "variable_alone")
            np.testing.assert_equal(v[audit], v_alone)
            np.testing.assert_equal(v_alone[:, :, 351:399], u[:, :, 351:399])
            np.testing.assert_equal(v_alone[:, :, 400] >= 8, u[:, :, 400] >= 8)
            endpoint, full = audit_exposure(v, mask.sum(), seed, e)
            assert audit_exposure(f, mask.sum(), seed, e).all()
            assert np.all(~full | endpoint)
            assert (
                full.sum()
                == np.all(
                    (v[audit, :, :351] == u[:, :, :351])
                    | (np.isnan(v[audit, :, :351]) & np.isnan(u[:, :, :351])),
                    axis=2,
                ).sum()
            )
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


def test_long_run_uses_separate_files_and_fresh_draws():
    assert PASSES == (1, 2, 4, 8, 16)
    assert fname("uci", 840, "fixed").name == "vary_fold_uci_840_fixed_16.npz"
    bank, raw, bit = synthetic()
    histories = []
    for e in PASSES:
        sample_rows = sample(bank, raw, bit, 840, e, "variable")
        audit = sample_rows[sample_rows[:, 0, 351] > 1000]
        audit = audit[np.argsort(audit[:, 0, 351])]
        assert np.all(np.isfinite(audit[:, :, 351:399]))
        if histories:
            np.testing.assert_equal(audit[:, :, 351:399], histories[0][:, :, 351:399])
            np.testing.assert_equal(audit[:, :, 400] >= 8, histories[0][:, :, 400] >= 8)
            assert not np.array_equal(audit[:, :, 400], histories[-1][:, :, 400])
            assert not np.array_equal(
                np.isnan(audit[:, :, :351]), np.isnan(histories[-1][:, :, :351])
            )
        histories.append(audit)


def test_interaction_with_shared_draws():
    data = {
        "undiluted": [6.0, 2.0],
        "fixed": [4.0, 1.0],
        "variable_alone": [3.0, 7.0],
        "variable": [2.0, 5.0],
    }
    rows = {a: {"distortion": np.asarray(row)} for a, row in data.items()}
    add_contrasts(rows)
    assert len(rows) == 10
    np.testing.assert_equal(rows["interaction"]["distortion"], [1.0, -1.0])
    np.testing.assert_equal(rows["undiluted_minus_variable_alone"]["distortion"], [3.0, -5.0])
    np.testing.assert_equal(rows["variable_alone_minus_variable"]["distortion"], [1.0, 2.0])


def test_group_omission_is_paired_and_uses_ratios_of_means():
    groups = np.array([7, 7, 9, 10])
    rows = np.array(
        [
            [10.0, 9.0, 10.0, 10.0],
            [20.0, 18.0, 20.0, 20.0],
            [10.0, 10.0, 10.0, 5.0],
            [10.0, 10.0, 10.0, 10.0],
        ]
    )
    out = list(leaveout("test", 16, {"variable": rows, "fixed": rows.copy()}, groups))
    assert len(out) == 3
    # The score ratios are 47/50 and 45/50. Removing both records for group 7
    # changes them to 20/20 and 15/20.
    assert out[0]["groups"] == 3
    assert np.isclose(out[0]["distortion"], 4.0)
    assert np.isclose(out[0]["minimum"], -7.5)
    assert np.isclose(out[0]["maximum"], 25.0)
    assert out[0]["positive"] == 2
    assert np.isclose(out[0]["max_abs_change"], 21.0)
    assert out[2]["regime"] == "fixed_minus_variable" and out[2]["max_abs_change"] == 0.0
