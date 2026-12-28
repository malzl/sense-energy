"""Common time series, block targets and strictly historical transforms."""

import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PILOT = ROOT / "code/scripts/icml_path_pilots"
OUT = ROOT / "results/experiments/icml_comparison/resolution"
CADENCES = {
    "loop": [60, 30, 15, 5],
    "redset": [60, 30, 15, 5],
    "ett": [60, 30, 15],
    "solar": [60, 30, 15],
    "entsoe": [60, 30, 15],
    "kdd": [60, 30],
    "sense": [60, 30],
}
KEYS = [f"{s}_{t}m" for s, ts in CADENCES.items() for t in ts]
METRICS = ["peak", "ramp", "duration", "passage"]


def wait_file(path, timeout=1600):
    t = time.monotonic()
    while not path.exists():
        if time.monotonic() - t > timeout:
            raise TimeoutError(path)
        time.sleep(2)
    return path


def load_data(key):
    source = key.split("_")[0]
    fine = f"{source}_{min(CADENCES[source])}m"
    with np.load(wait_file(OUT / "data" / (key + ".npz")), allow_pickle=False) as f:
        d = {k: f[k] for k in f.files if k not in ("item", "date", "day", "trust_name")}
    with np.load(wait_file(OUT / "data" / (fine + ".npz"))) as f:
        np.testing.assert_array_equal(d["ids"], f["ids"])
        # Hold the physical threshold fixed within each case across resolutions.
        d["threshold"] = np.load(OUT / "data" / (source + "_threshold.npy"), allow_pickle=False)
        np.testing.assert_allclose(
            d["threshold"],
            np.nanquantile(f["ctx"].astype("float64"), 0.90, axis=1),
            rtol=1e-6,
            atol=1e-6,
        )
        assert np.isfinite(d["threshold"]).all()
        assert d["ctx"].shape[1] * int(d["minutes"]) <= f["ctx"].shape[1] * int(f["minutes"]) + 60
    assert np.isfinite(d["y"]).all() and (d["se"] > 0).all()
    assert d["y"].shape[1] * int(d["minutes"]) == 1440
    return d


def targets(x, tau):
    """Return max, within-day max ramp, duration fraction and censored first crossing."""
    h = x.shape[-1]
    hit = x > np.asarray(tau).reshape(len(x), *([1] * (x.ndim - 1)))
    return np.stack(
        [
            x.max(-1),
            np.abs(np.diff(x, axis=-1)).max(-1),
            hit.mean(-1),
            np.where(hit.any(-1), hit.argmax(-1) + 1, h + 1) / h,
        ],
        axis=-1,
    )


def daily_lead(h, gap):
    """The incomplete issue day, if any, consumes one of the daily forecast steps."""
    return 1 + (gap + h - 1) // h


def blocks(ctx, h, gap, tau):
    """Align the past 24 h windows with the forecast, retaining only complete intervals."""
    trim = (-gap) % h
    end = ctx.shape[1] - trim
    n = end // h
    assert n >= 1
    days = ctx[:, end - n * h : end].reshape(len(ctx), n, h)
    use = np.isfinite(days).all(-1)
    v = targets(days, tau)
    # The last channel conveys average level to the grouped version.
    merged = np.concatenate([v, days.mean(-1, keepdims=True)], -1)
    a = np.where(use[..., None], merged, np.nan).astype("float32")
    return a.transpose(0, 2, 1), use.sum(1)


def grid(q, levels, n):
    p = (np.arange(n) + 0.5) / n
    pos = np.interp(p, levels, np.arange(len(levels)))
    i = pos.astype(int)
    z = np.sort(q.astype(float), axis=-1)
    return z[..., i] + (pos - i) * (z[..., np.ceil(pos).astype(int)] - z[..., i])


if __name__ == "__main__":
    # Compute once in the project environment to fix percentile interpolation across NumPy versions.
    for source, cadences in CADENCES.items():
        key = f"{source}_{min(cadences)}m"
        with np.load(OUT / "data" / (key + ".npz")) as f:
            threshold = np.nanquantile(f["ctx"], 0.90, axis=1).astype("float32")
        np.save(OUT / "data" / (source + "_threshold.npy"), threshold)
