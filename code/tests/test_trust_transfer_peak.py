"""Direct trust peak location and discrete hazard transfer checks."""

import numpy as np
import pandas as pd
import pytest

from sense_energy.experiments import trust_transfer_peak as tp
from sense_energy.experiments.trust_transfer_data import transfer_origins


def setup():
    index = pd.date_range("2023-01-01", "2024-04-05", tz="UTC", freq="30min")
    local = index.tz_convert("Europe/London")
    slot = local.hour * 2 + local.minute // 30
    wd = local.dayofweek
    y = pd.DataFrame(
        {
            "a": 40 + 17 * (slot == 16 + wd),
            "b": 11 + 35 * (slot == 13 + wd),
            "c": 20 + 9 * (slot == 22 + wd),
        },
        index=index,
    )
    trust = pd.Series({"a": "X", "b": "X", "c": "Y"})
    train = transfer_origins(index, "2023-04-05", "2023-05-30", 5)
    test = transfer_origins(index, "2024-03-31", "2024-03-31")
    eligibility = pd.DataFrame(True, index=[o.target_day for o in train + test], columns=y.columns)
    return y, trust, train, test, eligibility


def test_no_fitted_target_trust_labels_and_no_reading_after_issue_enters_forecast():
    y, trust, train, test, elig = setup()
    result = tp.direct_peak_predictions(y, trust, train, test, elig, weeks=2)
    changed = y.copy()
    # All target-trust training labels are forbidden, but the changed values
    # are allowed to be donors for the other trust's independent fold.
    changed.loc["2023-04":"2023-05", ["a", "b"]] *= 7
    # Alter D−1 after 16:30, including the entire evaluation day, for every site.
    changed.iloc[test[0].history_stop :] *= 500
    again = tp.direct_peak_predictions(changed, trust, train, test, elig, weeks=2)
    pd.testing.assert_frame_equal(result.query("trust=='X'"), again.query("trust=='X'"))
    assert (result.peak_kw > 0).all() and result.peak_slot.between(0, 45).all()
    assert set(result.trust) == {"X", "Y"}


def test_recent_complete_lags_and_sparse_history_fallback():
    y, trust, train, test, elig = setup()
    o = test[0]
    _, cases = tp._cases(y, trust, [], test, elig, 2)
    row = next(r for r in cases if r.trust == "X")
    d2 = (o.target_day - pd.DateOffset(days=2)).strftime("%Y-%m-%d")
    d7 = (o.target_day - pd.DateOffset(days=7)).strftime("%Y-%m-%d")
    aggregate = y[["a", "b"]].sum(axis=1).tz_convert("Europe/London")
    assert row.size_x[0] == pytest.approx(aggregate.loc[d2].max() / row.scale)
    assert row.size_x[1] == pytest.approx(aggregate.loc[d7].max() / row.scale)
    assert row.size_x[2] == pytest.approx(aggregate.loc[d2].std(ddof=0) / row.scale)
    assert row.t == -1 and np.isnan(row.y)
    # Every member has observations; no complete historical trust day exists.
    changed = y.copy()
    changed.loc[changed.index.minute == 0, "a"] = np.nan
    changed.loc[changed.index.minute == 30, "b"] = np.nan
    fallback = tp.direct_peak_predictions(changed, trust, [], test, elig, 2)
    x = fallback.query("trust=='X'").iloc[0]
    assert np.isfinite(x.peak_kw) and x.peak_slot in range(len(o.target_pos))
    assert tp._median_slot([0.1, 0.5, 0]) == 1  # cumulative event probability crosses 50%
    assert tp._median_slot([0.01, 0.01, 0]) == 2  # final event is certain


def test_forbidden_temporal_overlap_and_ineligible_members():
    y, trust, train, test, elig = setup()
    with pytest.raises(ValueError, match="Source training labels"):
        tp.direct_peak_predictions(y, trust, test, test, elig, 2)
    elig.loc[test[0].target_day, "b"] = False
    forecast = tp.direct_peak_predictions(y, trust, train, test, elig, (2, 6))
    assert set(forecast.trust) == {"Y"}
    assert set(forecast.method) == {"direct_peak_2w", "direct_peak_6w"}
