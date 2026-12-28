import json

import library_example as L
import library_queue as Q
import library_report as R
import numpy as np
import pandas as pd
import pytest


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


TRIAL = dict(step_size=24, input_size=48, learning_rate=0.1, max_steps=500, windows_batch_size=128, scaler_type=None, loss=2.0)
LEVEL = {24: (1.0, 2.0, 2.0, 1.5), 1: (1.0, 0.9, 1.25, 1.0)}  # in-sample at midnight and noon, held out at midnight and noon


def losses_of(spacing, series):
    a, b, c, d = LEVEL[spacing]
    rows = [("in", f, z, t, a, b) for f in range(4) for z in range(series) for t in range(5, L.YEAR)]
    rows += [("out", t % 5, z, t, c, d) for z in range(series) for t in range(5, L.YEAR)]
    rows += [("later", f, z, t, 4.0, 3.0 if spacing == 24 else 2.4) for f in range(5) for z in range(series) for t in range(374, 380)]
    return pd.DataFrame(rows, columns=["part", "fold", "zone", "day", "early", "late"])


def write_search(where, seed, step_size=24):
    trials = [{**TRIAL, "step_size": 25 - step_size, "loss": 3.0}, {**TRIAL, "step_size": step_size}]
    (where / f"search_{seed}.json").write_text(json.dumps(dict(seed=seed, best=1, trials=trials, insample_whole=[1.0, 2.0])))


def write_validation(where, seed, hourly):
    v = {"24": dict(own=2.0, midnight=2.0, every=4.0), "1": dict(own=hourly, midnight=2.1, every=hourly)}
    (where / f"validate_{seed}.json").write_text(json.dumps(dict(seed=seed, searched=2.0, **v)))


def test_report(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(R, "TABLES", tmp_path)
    for seed in (1, 2):
        write_search(tmp_path, seed)
        write_validation(tmp_path, seed, 3.0)
        for spacing in LEVEL:
            losses_of(spacing, 8).to_csv(tmp_path / f"fit_{seed}_{spacing}.csv", index=False)
    R.main()
    d = pd.read_csv(tmp_path / "library.csv").set_index(["spacing", "metric"]).value
    np.testing.assert_allclose([d["daily", k] for k in ("train", "held", "gap", "R_early", "R_late", "later")], [-100, 25, 125, 1, -0.5, 25], atol=1e-6)
    np.testing.assert_allclose([d["hourly", k] for k in ("train", "held", "gap")], [10, 20, 10], atol=1e-6)
    np.testing.assert_allclose([d["hourly_instead", k] for k in ("early_out", "late_out")], [37.5, 100 / 3], atol=1e-3)
    np.testing.assert_allclose([d["daily", "relative"], d["hourly", "relative"]], [75, 12], atol=1e-6)  # the bias
    t = pd.read_csv(tmp_path / "library_searches.csv")
    assert t.step_size.tolist() == [24, 24] and t.daily_tried.tolist() == [1, 1] and np.allclose(t.gap_daily, 125)
    v = pd.read_csv(tmp_path / "library_validation.csv").set_index(["seed", "scored", "spacing"]).loss
    assert len(v) == 12 and v[1, "library", "daily"] == 2 and v[2, "every_hour", "hourly"] == 3 and v[1, "every_hour", "daily"] == 4


def test_report_on_other_networks(tmp_path, monkeypatch):
    """Losses in one file per group of days, fewer cross-fits than searches, and a search with a diverged fit."""
    monkeypatch.setattr(L, "OUT", tmp_path)
    monkeypatch.setattr(R, "TABLES", tmp_path)
    where = L.folder("PatchTST", "traffic")
    where.mkdir()
    for seed in range(1, 11):
        write_search(where, seed, 24 if seed <= 8 else 1)
        write_validation(where, seed, 3.0 if seed <= 7 else 5.0)
    for seed in (1, 2, 3):
        for spacing in LEVEL:
            d = losses_of(spacing, 30)
            if (seed, spacing) == (3, 1):
                d.loc[d.part.eq("out") & d.day.eq(100), "late"] = np.inf
            for fold, part in d.groupby("fold"):
                part.to_csv(where / f"fit_{seed}_{spacing}_{fold}.csv", index=False)
    (where / "fit_4_24_0.csv").write_text("part,fold,zone,day,early,late\n")  # an unfinished cross-fit
    R.main()
    assert not (tmp_path / "library.csv").exists()
    d = pd.read_csv(tmp_path / "library_grid.csv").set_index(["network", "data", "spacing", "metric"])
    assert d.searches.eq(2).all() and np.isclose(d.value["PatchTST", "traffic", "daily", "relative"], 75)
    np.testing.assert_allclose(d.value["PatchTST", "traffic", "hourly_instead", "late_later"], 20, atol=1e-6)
    t = pd.read_csv(tmp_path / "library_grid_searches.csv")
    assert len(t) == 10 and t.bias_daily.notna().tolist() == [True] * 2 + [False] * 8
    p = pd.read_csv(tmp_path / "library_grid_predictions.csv").iloc[0]
    assert (p.searches, p.daily_chosen, p.hourly_wins_every_hour, p.hourly_wins_midnight, p.fitted) == (10, 8, 7, 0, 2)
    assert p.N1 and not p.N2 and p.N3 and p.N4
    np.testing.assert_allclose(t[["late_out_daily", "late_out_hourly"]].to_numpy()[:2], [[1.5, 1.0]] * 2, atol=1e-6)
    o = pd.read_csv(tmp_path / "library_grid_omitted.csv").set_index(["left_out", "spacing", "metric"]).value  # the diverged search is never used
    assert sorted(o.index.unique("left_out")) == [1, 2] and len(o) == 6
    np.testing.assert_allclose(o[1].to_numpy(), [100 / 3, 75, 12], atol=1e-3)


def test_leaving_one_search_out(tmp_path, monkeypatch):
    """The estimate without a search is the mean over the others."""
    monkeypatch.setattr(L, "OUT", tmp_path)
    for seed, factor in ((1, 1.0), (2, 1.0), (3, 4.0)):
        for spacing in LEVEL:
            d = losses_of(spacing, 8)
            if spacing == 1:
                d["late"] *= factor
            d.to_csv(tmp_path / f"fit_{seed}_{spacing}.csv", index=False)
    o = R.omitted("NHITS", "load").set_index(["left_out", "spacing", "metric"]).value
    np.testing.assert_allclose([o[s, "hourly_instead", "late_out"] for s in (1, 2, 3)], [100 * (1 - 2.5 / 1.5)] * 2 + [100 / 3])


def test_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "OUT", tmp_path)
    for part, n in (("quick", 3 * 10 * 12), ("slow", 2 * (5 * 12 + 5 * 2))):
        t = Q.tasks(part)
        made = [str(q[2]) for q in t]
        assert len(t) == n == len(set(made)) and Q.ready(t) == 0
        for i, (command, needs, _) in enumerate(t):
            assert command[0] == "search" if needs is None else str(needs) in made[:i]  # every input is made earlier in the list
    assert {(q[0][3], q[0][5]) for p in ("quick", "slow") for q in Q.tasks(p)} == {(n, d) for n in L.NETWORKS for d in L.PANELS} - {("NHITS", "load")}
    t = [q for q in Q.tasks("quick") if q[1] is not None]
    assert Q.ready(t) is None
    t[5][1].parent.mkdir()
    t[5][1].write_text("{}")
    assert t[Q.ready(t)][1] == t[5][1]


@pytest.mark.skipif(not L.FEV.exists(), reason="needs the public datasets")
@pytest.mark.parametrize(("data", "series", "tail"), [("load", 8, 12), ("traffic", 30, 0)])
def test_panel(data, series, tail):
    y, start = L.panel(data)
    assert y.shape == (series, L.LAST * 24 + tail) and start.hour == 0 and (y.mean(1) > 0).all()


def test_passes(monkeypatch):
    monkeypatch.setattr(L, "blocks", lambda seed: (None, np.where(np.arange(L.YEAR) < 20, 0, 9)))
    config = dict(input_size=48, max_steps=100, windows_batch_size=64)
    days = ((L.YEAR - 20 - L.HISTORY) - 2) + 4 * (L.YEAR - 2)  # the first group holds out 20 days, the other four none
    monkeypatch.setattr(L, "split", lambda g, f: (np.arange(25, L.YEAR), None) if f == 0 else (np.arange(L.YEAR), None))
    np.testing.assert_allclose(R.passes(1, config), [6400 * 5 / (8 * days), 6400 * 5 / (8 * (24 * days - 5 * 23))])
