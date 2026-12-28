import json

import library_example as L
import library_report as R
import numpy as np
import pandas as pd


def test_no_window_shares_a_reading_with_a_held_out_one():
    for seed in range(1, 11):
        block, group = L.blocks(seed)
        assert len(block) == L.YEAR and np.bincount(block).tolist() == [28] * 12 + [29]
        assert all(len(np.unique(group[block == b])) == 1 for b in range(13))
        scored = np.zeros(L.YEAR, int)
        for fold in range(L.FOLDS):
            train, held = L.split(group, fold)
            scored[held] += 1
            read = np.unique([held - k for k in range(L.HISTORY + 1)])  # days that enter held-out windows
            seen = np.concatenate([np.arange(a, b) for a, b in L.runs(train)])
            assert np.array_equal(seen, train) and not np.intersect1d(read, seen).size
        assert (scored == 1).all()


def test_errors_by_origin():
    """Only the hours from noon count, the midnight forecast comes first, and errors are relative to the mean load."""
    start = pd.Timestamp("2004-01-01")
    out = []
    for origin, miss in ((0, 3.0), (12, 5.0), (24, 3.0)):  # the last forecast has no noon update inside the table
        issue = start + pd.Timedelta(days=10, hours=origin)
        ds = pd.date_range(issue, periods=24, freq="h")
        y = np.arange(24.0) + 50
        out.append(pd.DataFrame(dict(unique_id="02|007", ds=ds, cutoff=issue - L.HOUR, y=y, NHITS=y + np.where(ds.hour >= 12, miss, 99))))
    key, loss = L.losses(pd.concat(out), "NHITS", start, np.array([1.0, 1.0, 200.0]))
    np.testing.assert_array_equal(key, [[2, 7, 10]])
    np.testing.assert_allclose(loss, [[1.5, 2.5]])


def test_frames():
    y = np.arange(48.0 * 3).reshape(2, 72)
    f = L.frame(y, pd.Timestamp("2004-01-01"), 1, 2, tail=12)
    assert f.unique_id.unique().tolist() == ["00|001", "01|001"] and len(f) == 72
    np.testing.assert_array_equal(f.y[:36], np.arange(24, 60))
    assert f.ds.iloc[0] == pd.Timestamp("2004-01-02")
    assert L.runs([0, 1, 2, 5, 6]) == [(0, 3), (5, 7)]


def test_report(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(R, "TABLES", tmp_path)
    trial = dict(step_size=24, input_size=48, learning_rate=0.1, max_steps=500, windows_batch_size=128, scaler_type=None, loss=2.0)
    level = {24: (1.0, 2.0, 2.0, 1.5), 1: (1.0, 0.9, 1.25, 1.0)}
    for seed in (1, 2):
        (tmp_path / f"search_{seed}.json").write_text(json.dumps(dict(seed=seed, best=1, trials=[{**trial, "step_size": 1, "loss": 3.0}, trial],
                                                                      insample_whole=[1.0, 2.0])))
        for spacing, (a, b, c, d) in level.items():
            rows = [("in", f, z, t, a, b) for f in range(4) for z in range(8) for t in range(5, L.YEAR)]
            rows += [("out", 0, z, t, c, d) for z in range(8) for t in range(5, L.YEAR)]
            rows += [("later", f, z, t, 4.0, 3.0) for f in range(5) for z in range(8) for t in range(374, 380)]
            pd.DataFrame(rows, columns=["part", "fold", "zone", "day", "early", "late"]).to_csv(tmp_path / f"fit_{seed}_{spacing}.csv", index=False)
    R.main()
    d = pd.read_csv(tmp_path / "library.csv").set_index(["spacing", "metric"]).value
    np.testing.assert_allclose([d["daily", k] for k in ("train", "held", "gap", "R_early", "R_late", "later")], [-100, 25, 125, 1, -0.5, 25], atol=1e-6)
    np.testing.assert_allclose([d["hourly", k] for k in ("train", "held", "gap")], [10, 20, 10], atol=1e-6)
    np.testing.assert_allclose([d["hourly_instead", k] for k in ("early_out", "late_out")], [37.5, 100 / 3], atol=1e-3)
    t = pd.read_csv(tmp_path / "library_searches.csv")
    assert t.step_size.tolist() == [24, 24] and t.daily_tried.tolist() == [1, 1] and np.allclose(t.gap_daily, 125)


def test_passes(monkeypatch):
    monkeypatch.setattr(L, "blocks", lambda seed: (None, np.where(np.arange(L.YEAR) < 20, 0, 9)))
    config = dict(input_size=48, max_steps=100, windows_batch_size=64)
    days = ((L.YEAR - 20 - L.HISTORY) - 2) + 4 * (L.YEAR - 2)  # the first group holds out 20 days, the other four none
    monkeypatch.setattr(L, "split", lambda g, f: (np.arange(25, L.YEAR), None) if f == 0 else (np.arange(L.YEAR), None))
    np.testing.assert_allclose(R.passes(1, config), [6400 * 5 / (8 * days), 6400 * 5 / (8 * (24 * days - 5 * 23))])
