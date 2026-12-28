"""Reconstruct calendar membership and past readings, without calculating forecast scores."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def ontario(raw):
    x = pd.concat(
        [pd.read_csv(raw / f"PUB_DemandZonal_{yr}.csv", skiprows=3) for yr in range(2019, 2026)]
    )
    # Independent calendar calculation. Day 1, hour 1 is position 0.
    epoch = pd.Timestamp("2019-01-01")
    slot = (pd.to_datetime(x.Date) - epoch).dt.days.to_numpy() * 24 + x.Hour.to_numpy() - 1
    assert (np.diff(slot) == 1).sum() == len(x) - 2
    panel = np.full((slot[-1] + 1, 9), np.nan)
    names = [
        "Northwest",
        "Northeast",
        "Ottawa",
        "East",
        "Toronto",
        "Essa",
        "Southwest",
        "Niagara",
        "West",
    ]
    panel[slot] = x[names].to_numpy()
    missing = (pd.Timestamp("2025-05-01") - epoch).days * 24
    assert np.isnan(panel).sum() == 9 and np.isnan(panel[missing]).all()
    past = panel.copy()
    past[missing] = past[missing - 168]
    complete = pd.date_range("2019-02-04", "2025-12-22", freq="7D").difference(
        pd.DatetimeIndex(["2025-04-28"])
    )
    return epoch, panel, past, complete, 279


def brazil(raw):
    x = pd.concat([pd.read_csv(raw / f"CURVA_CARGA_{yr}.csv", sep=";") for yr in range(2020, 2026)])
    epoch = pd.Timestamp("2020-01-01")
    clock = pd.date_range(epoch, "2025-12-31 23:00", freq="h")
    columns = []
    for zone in ("N", "NE", "S", "SE"):
        d = x.loc[x.id_subsistema == zone].sort_values("din_instante")
        np.testing.assert_array_equal(pd.to_datetime(d.din_instante), clock)
        columns.append(d.val_cargaenergiahomwmed.to_numpy())
    panel = np.column_stack(columns)
    assert np.isfinite(panel).all() and (panel > 0).all()
    complete = pd.date_range("2020-02-03", "2025-12-22", freq="7D")
    return epoch, panel, panel, complete, 228


def check(raw, output, exact, task, pathfm=None, fingerprints=None):
    epoch, panel, past, complete, test_count = {"ontario": ontario, "brazil": brazil}[task](raw)
    nseries = panel.shape[1]
    ids = pd.Series(np.arange(len(complete)), index=complete)
    hashes = {}
    for part in ["train", "test"]:
        m = pd.read_csv(output / f"chronos_{task}_{part}_meta.csv", parse_dates=["date"])
        dates = complete[28:80] if part == "train" else complete[80:]
        assert len(dates) == (52 if part == "train" else test_count)
        date = pd.DatetimeIndex(m.date)
        np.testing.assert_array_equal(date.to_numpy(), np.tile(dates.to_numpy(), nseries))
        np.testing.assert_array_equal(m.j, np.repeat(np.arange(nseries), len(dates)))
        begin = (date - epoch).days.to_numpy() * 24
        assert np.all(begin >= 672)
        src = m.j.to_numpy()
        np.testing.assert_array_equal(src, m.cluster)
        np.testing.assert_array_equal(m.week, date.weekday)
        np.testing.assert_array_equal(m.day, (date - complete[80]).days)
        np.testing.assert_array_equal(m.b, m.day // 14)
        with np.load(output / f"{task}_{part}_contexts.npz") as f:
            context = f["context"]
            np.testing.assert_array_equal(f["series"], src)
            np.testing.assert_array_equal(f["block"], (date - complete[80]).days // 14)
        np.testing.assert_array_equal(
            context, past[begin[:, None] + np.arange(-672, 0), src[:, None]]
        )
        if pathfm is not None:
            rows = pd.read_csv(fingerprints)
            rows = rows[(rows.task == task) & (rows.part == part)]
            assert len(rows) == 1
            r = rows.iloc[0]
            paths = np.load(pathfm / f"{task}_{part}_pathfm.npy", mmap_mode="r")
            assert paths.dtype == "<f4" and paths.shape == (len(m), 112, 168)
            assert np.isfinite(paths).all() and r.n == len(m)
            assert r.context_float64_sha256 == digest(context.astype("<f8"))
            assert r.context_float32_sha256 == digest(context.astype("<f4"))
            assert r.forecast_float32_sha256 == digest(paths)
            print(part, len(m), "PathFM input and forecast fingerprints verified")
        # Compare labels only to the same calendar positions in the public reports.
        with np.load(output / f"chronos_{task}_{part}_x.npz") as f:
            h, y = f["h"], f["y"]
        assert h.shape == (len(m), 28, 168) and np.isfinite(h).all() and (h >= 0).all()
        scale = context.mean(1)
        np.testing.assert_array_equal(
            y, panel[begin[:, None] + np.arange(168), src[:, None]] / scale[:, None]
        )
        levels = np.load(output / f"chronos_{task}_{part}_other.npy", mmap_mode="r")
        assert levels.shape == h.shape
        # The 28 most recent complete weeks must all precede issue, including after the gap.
        for lag in range(1, 29):
            donors = complete[ids.loc[date].to_numpy() - lag]
            from_hour = (donors - epoch).days.to_numpy() * 24
            assert np.all(from_hour + 168 <= begin)
            np.testing.assert_array_equal(
                levels[:, -lag],
                panel[from_hour[:, None] + np.arange(168), src[:, None]] / scale[:, None],
            )
        for key, a in [("context", context), ("target", y), ("donors", levels), ("paths", h)]:
            hashes[f"{part}_{key}"] = digest(a)
        print(part, len(m), "contexts, calendar positions, outcome dates and donor weeks verified")
    if exact:
        rows = (HERE / f"{task}_arrays.sha256").read_text().splitlines()
        assert {k: h for h, k in (row.split() for row in rows)} == hashes
        print("All saved array hashes agree")
    return hashes


def main(task):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--pathfm", type=Path, help="directory with the saved PathFM paths")
    parser.add_argument("--fingerprints", type=Path, help="fingerprints.csv from PathFM")
    args = parser.parse_args()
    if (args.pathfm is None) != (args.fingerprints is None):
        parser.error("--pathfm and --fingerprints must be supplied together")
    if not __debug__:
        raise RuntimeError("Enable assertions for data and date checks")
    check(args.raw, args.output, args.exact, task, args.pathfm, args.fingerprints)
