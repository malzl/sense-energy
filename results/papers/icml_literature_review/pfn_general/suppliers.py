"""Separate changes to the quantile grid from changes to the marginal model."""

from pathlib import Path

import numpy as np
import pandas as pd
from combine_paths import assign, crps, exact, primary, report, weights
from scipy.ndimage import gaussian_filter1d
from streams import CACHE, LEVELS, Q13, V2, hospital, public, quantiles

HERE = Path(__file__).parent


def cases(g, stores=None):
    ix = g["subset"]
    n = g["path"].shape[1]
    obs = g["y"][ix]
    m = obs.shape[-1]
    x = g["path"]
    q = g["q"][ix, :m]
    k = np.abs(LEVELS[:, None] - Q13).argmin(0)
    np.testing.assert_allclose(LEVELS[k], Q13)
    sets = {
        "Base full": quantiles(q, n),
        "Base 13": quantiles(q[..., k], n, Q13),
        "Base trimmed": np.clip(
            quantiles(q, n), q[..., k[0]][:, None, :], q[..., k[-1]][:, None, :]
        ),
    }
    if stores:
        sources, roster, key = stores
        j = g["name"]
        ids = key.loc[[(j, d) for d in g["dates"][ix]]].values
        for code, a in sources.items():
            fq = np.sort(a[ids].astype(float) / roster.loc[j, "scale_kwh"], axis=-1).clip(min=0)
            assert np.isfinite(fq).all()
            sets[code] = quantiles(fq, n, Q13)
        np.testing.assert_allclose(sets["Large temp"], quantiles(g["mixed"][ix], n, Q13))
    out = {}

    def score(name, v):
        if stores:
            v = v.clip(min=0)
        s = crps(primary(v), primary(obs))

        def ramps(a):
            return np.abs(np.diff(a, axis=-1)).max(-1, keepdims=True)

        a = ramps(v)
        b = ramps(obs)
        out[name] = dict(
            step=s[:, :m].mean(-1), combined=s @ weights(m), peak=s[:, -1], ramp=crps(a, b)[:, 0]
        )

    score("PathFM", x)
    for k, q in sets.items():
        rank = assign(x, q)
        score(k + " ranks", rank)
        score(k + " exact", exact(x, q))
        score(k + " filter", x + gaussian_filter1d(rank - x, 1.5, axis=-1))
    return dict(
        name=g["name"],
        source=g["source"] + "_suppliers",
        group=g["group"],
        dates=g["dates"][ix],
        metrics=out,
        draws=n,
    )


if __name__ == "__main__":
    report([cases(g) for g in public()])
    roster = pd.read_csv(V2 / "roster.csv").set_index("j")
    frame = pd.read_parquet(CACHE / "cases.parquet")
    frame["d"] = (frame.day - pd.Timestamp("2025-06-01")).dt.days
    frame["id"] = np.arange(len(frame))
    key = frame.set_index(["j", "d"], verify_integrity=True).id
    names = {
        "Chronos 2": "chronos2_c8192_none",
        "Large": "large_c8192_none",
        "Large calendar": "large_c32768_flag",
        "Large temp": "large_c32768_temp",
        "LightGBM": "lgb_long_temp_refit",
    }
    sources = {
        k: np.load(V2 / "forecasts/d01" / (v + ".npy"), mmap_mode="r") for k, v in names.items()
    }
    report([cases(g, (sources, roster, key)) for g in hospital()])
