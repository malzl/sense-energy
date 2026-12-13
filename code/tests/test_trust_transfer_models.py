"""The trust-transfer comparison must give Chronos only the chosen site's history."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from sense_energy.experiments import trust_transfer_models as models


def test_context_stops_before_issue_and_cache_depends_only_on_used_readings(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    index = pd.date_range("2024-12-01", "2025-04-01 23:30", freq="30min", tz="UTC")
    issue = pd.Timestamp("2025-03-30 16:30", tz="Europe/London").tz_convert("UTC")
    dates = pd.DatetimeIndex(["2025-03-31"])
    eligible = pd.DataFrame({"A": [True], "B": [False]}, index=dates)
    actual = pd.DataFrame({"A": np.arange(len(index), dtype=float), "B": 7.0}, index=index)
    actual.loc[issue - timedelta(hours=1), "A"] = np.nan
    snapshots = []

    class Pipeline:
        model_context_length = 8192

        def predict_quantiles(
            self, inputs, *, prediction_length, quantile_levels, batch_size, cross_learning
        ):
            assert not cross_learning
            assert quantile_levels == [0.1, 0.5, 0.9]
            assert inputs.shape[:2] == (1, 1)
            snapshots.append(inputs[0, 0].numpy().copy())
            median = torch.arange(prediction_length, dtype=torch.float32)[None, :]
            return [torch.stack((median - 1, median, median + 1), dim=-1)], [median]

    monkeypatch.setattr(models, "_checkpoint", lambda *_: Pipeline())
    monkeypatch.setattr(models, "version", lambda *_: "test")
    fc = models.run_chronos(actual, eligible, tmp_path, device="cpu")
    for w, captured in zip((2, 6, 12), snapshots, strict=True):
        # Spring forward occurs inside all three local-calendar context windows.
        assert len(captured) == w * 336 - 2
        assert np.isnan(captured[-2])
        assert captured[-1] == actual.loc[issue - timedelta(minutes=30), "A"]
        assert fc[w].index[0] == dates[0].tz_localize("Europe/London").tz_convert("UTC")
        np.testing.assert_array_equal(fc[w].A, np.arange(15, 63))
        assert fc[w].B.isna().all()
        quantiles = pd.read_parquet(tmp_path / f"chronos2_{w}w.parquet")
        assert (quantiles.q10.A == fc[w].A - 1).all()
        assert (quantiles.q90.A == fc[w].A + 1).all()

    actual.loc[issue:, "A"] = -123.0
    actual.loc[:, "B"] = -999.0
    again = models.run_chronos(actual, eligible, tmp_path, device="cpu")
    assert len(snapshots) == 3
    assert all(fc[w].equals(again[w]) for w in fc)

    actual.loc[issue - timedelta(minutes=30), "A"] = 17.0
    models.run_chronos(actual, eligible, tmp_path, device="cpu")
    assert len(snapshots) == 6
    assert all(context[-1] == 17.0 for context in snapshots[3:])

    changed_eligibility = eligible.assign(B=True)
    short = models.run_chronos(
        actual, changed_eligibility, tmp_path, windows=(2,), device="cpu", batch_size=1
    )
    assert list(short) == [2]
    assert short[2].notna().all().all()
    assert len(snapshots) == 8
