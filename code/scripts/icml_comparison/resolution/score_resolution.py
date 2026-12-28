"""Empirical CRPS at identical horizons for direct and path forecasts."""

import argparse
import hashlib
import sys
import time

import numpy as np
import pandas as pd
from paired import KEYS, METRICS, OUT, PILOT, blocks, grid, load_data, targets, wait_file
from scipy.optimize import isotonic_regression

sys.path.insert(0, str(PILOT))
from baselines import _ranked, paths  # noqa: E402


def crps(x, y):
    # Members on last axis. Sorted-sample form of the empirical score.
    n = x.shape[-1]
    u = (2 * np.arange(n) + 1) / n - 1
    return (np.abs(x - y[..., None]) - np.sort(x, axis=-1) * u).mean(-1)


def fpt_ppf(raw, n):
    # P(first crossing <=t) = P(prefix maximum > threshold).
    c = np.array([isotonic_regression(v).x for v in raw])
    assert np.isfinite(c).all() and (np.diff(c, axis=1) >= -1e-8).all()
    return np.stack([(v.searchsorted((np.arange(n) + 0.5) / n) + 1) / c.shape[1] for v in c])


def empirical(a, n):
    result = []
    for hist in a:
        v = hist[np.isfinite(hist)]
        assert len(v) > 0
        result.append(np.quantile(v, (np.arange(n) + 0.5) / n, method="averaged_inverted_cdf"))
    return np.stack(result)


def score(engine, key):
    t0 = time.monotonic()
    out = OUT / "scores" / engine / (key + ".parquet")
    cached = wait_file(OUT / engine / (key + ".npz"))
    # Check the lead before trusting an existing score from an earlier run.
    with np.load(OUT / "data" / (key + ".npz")) as meta, np.load(cached) as forecast:
        h = int(meta["horizon"])
        gap = int(meta["gap"])
        expected = 1 + ((-gap) % h + gap) // h
        if int(forecast.get("daily_lead", 1)) != expected:
            raise ValueError(f"{engine} {key} needs a new daily forecast at lead {expected}")
    if out.exists() and out.stat().st_mtime_ns >= cached.stat().st_mtime_ns:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    p = load_data(key)
    with np.load(cached) as f:
        q = {k: f[k] for k in f.files}
    np.testing.assert_array_equal(q["ids"], p["ids"])
    if not np.array_equal(q["threshold"], p["threshold"]):
        # The TimesFM environment used a different interpolation precision.
        # The threshold only enters its block inputs. Verify all features exactly.
        assert engine == "timesfm"
        a, b = [
            blocks(p["ctx"], int(p["horizon"]), int(p["gap"]), v)[0]
            for v in (p["threshold"], q["threshold"])
        ]
        np.testing.assert_array_equal(a, b)
        print(key, "all block inputs identical", flush=True)
    h = int(p["horizon"])
    assert int(q.get("daily_lead", 1)) == 1 + (int(p["gap"]) + h - 1) // h
    lev = q["lev"]
    y = p["y"].astype(float)
    tau = p["threshold"]
    actual = targets(y, tau)
    assert np.isfinite(actual).all()
    ref = np.load(wait_file(OUT / "pathfm" / (key + ".npy")))
    assert ref.shape == (len(y), 32, h) and np.isfinite(ref).all()
    scales = np.stack([p["se"], p["se"], np.ones(len(y)) / 24, np.ones(len(y)) / 24], 1)
    assert np.min(q["days"]) > 0
    forecast = {}

    def add(name, n, values, step=None):
        assert values.shape == (len(y), len(METRICS), n)
        losses = crps(values, actual) / scales
        assert np.isfinite(losses).all() and (losses >= -1e-8).all()
        scores = dict(zip(METRICS, losses.T, strict=True))
        if step is not None:
            scores["step"] = crps(step, y).mean(1) / p["se"]
        forecast[(name, n)] = scores

    def add_paths(name, x):
        assert np.isfinite(x).all()
        add(name, x.shape[1], targets(x, tau).swapaxes(1, 2), x.swapaxes(1, 2))

    arr, _ = blocks(p["ctx"], h, int(p["gap"]), tau)
    if engine == "base":
        add("history", 32, np.stack([empirical(v, 32) for v in arr[:, :4].transpose(1, 0, 2)], 1))
    # A single random stream per case block and path count, reused across forecasters.
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    for n in [8, 16, 32]:
        if engine == "base":
            add_paths("pathfm", ref[:, :n])
            fp = fpt_ppf(q["prefix"], n)
            for tag in ["", "_group"]:
                direct = np.stack(
                    [
                        grid(q["peak"], lev, n),
                        grid(q["ramp" + tag], lev, n),
                        grid(q["duration" + tag], lev, n),
                        fp,
                    ],
                    axis=1,
                )
                add("native" + tag, n, direct)
        add("block", n, grid(q["block"], lev, n))
        add("block_group", n, grid(q["block_group"], lev, n))
        z = grid(q["q"], lev, n)
        add_paths("rank_pathfm", _ranked(z, ref[:, :n]))
        if engine == "base" and n < 32:
            # Replace only path values, with the marginal forecast of all 32 PathFM samples.
            raw = np.quantile(
                ref, (np.arange(n) + 0.5) / n, axis=1, method="averaged_inverted_cdf"
            ).transpose(1, 2, 0)
            add_paths("rank_own", _ranked(raw, ref[:, :n]))
        chunks = []
        for start in range(0, len(y), 64):
            s = slice(start, start + 64)
            chunks.append(
                paths(p["ctx"][s], q["q"][s], q["qd"][s], lev, n=n, seed=[729, seed, n, start])
            )
        for name in sorted(chunks[0]):
            add_paths(name, np.concatenate([part[name] for part in chunks]))
        # All three rank methods preserve the same discrete values at each time.
        for method in ["baron_rank", "asktwice_rank"]:
            np.testing.assert_allclose(
                forecast[(method, n)]["step"],
                forecast[("rank_pathfm", n)]["step"],
                rtol=2e-6,
                atol=2e-7,
            )
    frames = []
    for (name, n), values in forecast.items():
        df = pd.DataFrame(values)
        df = df.assign(
            engine=engine,
            method=name,
            members=n,
            source=key.split("_")[0],
            minutes=int(p["minutes"]),
            item=p["ids"],
            dim=p["dim"],
            window=p["window"],
        )
        if key.startswith("sense"):
            df = df.assign(j=p["j"], trust=p["trust"], block=p["block"])
        frames.append(df)
    a = pd.concat(frames, ignore_index=True)
    tmp = out.with_suffix(".partial")
    a.to_parquet(tmp, index=False)
    tmp.replace(out)
    print(engine, key, len(y), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="+", default=["base", "timestral", "timesfm"])
    parser.add_argument("--keys", nargs="+", default=KEYS)
    args = parser.parse_args()
    for model in args.model:
        for key in args.keys:
            score(model, key)
