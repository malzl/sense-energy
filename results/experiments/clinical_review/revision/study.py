"""Common masks and conditional path generator. No look-ahead in schedule choice."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CACHE = HERE / "private"
CACHE.mkdir(exist_ok=True)
sys.path.insert(0, str(BASE / "window"))
import decision as w  # noqa: E402
from common import bank_holidays as bank_holidays  # noqa: E402
from common import load_panel as load_panel  # noqa: E402
from score import crps13 as crps13  # noqa: E402

# Legacy helpers prepend sibling paths. Keep revision scripts first on subsequent imports.
sys.path.insert(0, str(HERE))

V2 = w.V2
r = w.r
acute = w.acute
tiny = acute[np.argmin(r.scale_kwh.to_numpy()[acute])]
scale = r.scale_kwh.to_numpy()
assert 24 < scale[tiny] * 2 < 26


def eric(year):
    data = pd.read_parquet(f"code/data/interim/eric_{year}_{str(year + 1)[-2:]}_site.parquet")
    return data.drop_duplicates("site_code").set_index("site_code").reindex(r.site).reset_index()


def cohorts(j, early=False):
    e = eric(2024 if early else 2025)
    active = e.chp_elec_output_kwh.to_numpy() > 0
    units = e.chp_units.to_numpy() > 0
    assert (active[acute].sum(), units[acute].sum()) == ((8, 8) if early else (7, 8))
    assert np.all(units[acute] == r.chp.to_numpy()[acute])
    assert not np.any((units & ~active)[acute[acute != tiny]])
    return {
        "acute": np.isin(j, acute),
        "generating": active[j],
        "no reported output": ~active[j],
        "installed": units[j],
        "no unit": ~units[j],
        "without low import": j != tiny,
    }


def write(name, rows):
    df = pd.DataFrame(rows)
    assert len(df)
    df.to_csv(HERE / (name + ".csv"), index=False, float_format="%.9g")


def readmodel(model, lead=1):
    p = (
        CACHE / (model + ".npy")
        if model in ("tree", "nn_calendar", "nn_weather")
        else V2 / f"forecasts/d{lead:02d}/{model}.npy"
    )
    return np.load(p, mmap_mode="r")


def native(kind, sub):
    with np.load(CACHE / f"{kind}.npz") as f:
        np.testing.assert_array_equal(f["ids"], sub.index)
        return f["q"].astype(float), f["levels"]


def native13(test, sub):
    q, levels = native("slots", sub)
    take = np.searchsorted(levels, w.TAU)
    np.testing.assert_array_equal(levels[take], w.TAU)
    fresh = np.full((len(test), 48, len(w.TAU)), np.nan)
    with np.load(CACHE / "warmup.npz") as z:
        assert not np.intersect1d(z["ids"], sub.index).size
        np.testing.assert_array_equal(levels, z["levels"])
        fresh[z["ids"]] = z["q"][..., take]
        assert set(
            test.index[test.j.isin(acute) & ~test.clock_change & test.observed.eq(48)]
        ) == set(np.r_[sub.index, z["ids"]])
    fresh[sub.index] = q[..., take]
    return fresh


def paths(test, sub, m):
    """Use complete days ending by midnight at least 16.5 hours before issue."""
    rank = np.full((len(sub), 48, 28), -1, dtype=np.int16)
    for j in np.unique(sub.j):
        g = test[(test.j == j) & ~test.clock_change & test.observed.eq(48)].sort_values("d")
        d = g.d.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        t = np.flatnonzero(end >= 28)
        donors = end[t, None] + np.arange(-28, 0)
        ix = sub.index.get_indexer(g.index[t])
        assert (ix >= 0).all() and (d[donors] <= d[t, None] - 2).all()
        q = np.maximum(m[g.index].astype(float), 0)
        err = (w.y[d, j] - q[..., 6]) / np.maximum(0.01 * scale[j], q[..., 11] - q[..., 1])
        rank[ix] = err[donors].transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1)
    assert rank.min() == 0 and rank.max() == 27
    q = np.maximum(m[sub.index].astype(float), 0)
    return np.take_along_axis(w.interpolate(w.GRID, w.TAU, q), rank, axis=-1), rank


def masks(sub, early, groups):
    tname = "confirm" if early else "test"
    with np.load(V2 / f"inputs/temperature_{tname}_d01.npz") as z:
        daily = z["past"].reshape(-1, 48, 77).astype(float).mean(1)
        if not early:
            np.testing.assert_allclose(
                daily[sub.d, sub.j],
                z["future"][sub.index, -48:].astype(float).mean(1),
                atol=0.00001,
            )
    hist = (
        (w.date >= "2023-06-01") & (w.date < ("2024-06-01" if early else "2025-06-01")) & ~w.clock
    )
    dm = sub.day.dt.month.to_numpy()
    return {
        **groups,
        "Oct-Mar": (dm >= 10) | (dm <= 3),
        "Dec-Feb": (dm == 12) | (dm <= 2),
        "cold day": daily[sub.d, sub.j] < np.quantile(daily[hist], 0.1, axis=0)[sub.j],
    }
