"""Paired empirical CRPS and a separate simulated battery decision. No GPU."""

import argparse
import time

import numpy as np
import pandas as pd
from numba import njit
from panel import CLINICAL, RESULT, eligible, sources

SCORES = RESULT / "scores"
N = 32


def crps(x, y):
    # scenarios on axis 1, any remaining dimensions are independently scored
    n = x.shape[1]
    c = ((2 * np.arange(n) + 1) / n - 1).reshape(1, n, *([1] * (x.ndim - 2)))
    return (np.abs(x - y[:, None]) - np.sort(x, axis=1) * c).mean(1)


def functionals(x, tau, clinical):
    peak = x.max(-1)
    above = x > tau.reshape(-1, *([1] * (x.ndim - 1)))
    out = dict(
        peak=peak,
        ramp=np.abs(np.diff(x, axis=-1)).max(-1),
        total=x.sum(-1),
        minimum=x.min(-1),
        time=x.argmax(-1) + 1,
        passage=np.where(above.any(-1), above.argmax(-1) + 1, x.shape[-1] + 1),
    )
    if clinical:
        out["duration"] = (x >= 0.9 * peak[..., None]).sum(-1)
        out["storage"] = oracle(x)
    return out


def oracle(x):
    y = -np.sort(-x, axis=-1)
    k = np.arange(1, x.shape[-1] + 1)
    return np.maximum.reduce(
        (y[..., 0] - 0.2, ((np.cumsum(y, axis=-1) - 0.8) / k).max(-1), np.zeros_like(y[..., 0]))
    )


@njit
def deliver(x, c):
    energy = 0.8
    peak = 0.0
    for load in x:
        used = min(max(0.0, load - c), 0.2, energy)
        energy -= used
        peak = max(peak, load - used)
    return peak


@njit
def battery(x, y):
    out = np.empty(len(y))
    for i in range(len(x)):
        hi = x[i].max()
        lo = max(0.0, min_peak(x[i]) - 0.2)
        best = np.inf
        plan = 0.0
        for j in range(64):
            c = lo + (hi - lo) * j / 63.0
            loss = 0.0
            for member in x[i]:
                loss += deliver(member, c)
            if loss < best:
                best = loss
                plan = c
        out[i] = y[i].max() - deliver(y[i], plan)
    return out


@njit
def min_peak(x):
    v = np.inf
    for m in x:
        v = min(v, m.max())
    return v


def score(x, y, tau, se, clinical, direct=False, decision=False):
    assert np.isfinite(x).all()
    # Site scale applies only to loads. Public loads use seasonal errors as in the released scorer.
    norm = se
    fac = 100 if clinical else 1
    y = y.astype(float) / norm[:, None]
    x = x.astype(float) / norm[:, None, None]
    tau = tau / norm
    truth = functionals(y, tau, clinical)
    if direct:
        assert x.shape == (len(y), 4, N)
        val = {k: x[:, i] for i, k in enumerate(["total", "peak", "minimum", "ramp"])}
    else:
        assert x.shape == (len(y), N, y.shape[1])
        val = functionals(x, tau, clinical)
    loss = {}
    for k, v in val.items():
        factor = 1 if k in {"time", "duration", "passage"} else fac
        loss[k] = factor * crps(v, truth[k])
        if k in {"peak", "ramp"}:
            a = np.sort(v, axis=1)
            loss[k + "_coverage"] = ((a[:, 3] <= truth[k]) & (a[:, -4] >= truth[k])).astype(float)
    if not direct:
        loss["step"] = fac * crps(x, y).mean(1)
        if decision:
            loss["reduction"] = battery(x, y)
            loss["perfect"] = y.max(1) - truth["storage"]
            assert (loss["reduction"] >= -1e-8).all() and (
                loss["reduction"] <= loss["perfect"] + 1e-8
            ).all()
    return pd.DataFrame(loss)


def paths(src, engine, groups):
    for group in groups:
        if group == "rank":
            if src.startswith("sense") and engine == "base":
                yield "projection_rank", np.load(RESULT / "projection" / (src + "_rank.npy"))
        elif group == "oracle":
            with np.load(RESULT / "base/synthetic.npz") as f:
                yield "oracle", f["truth"]
        elif group in ("pathfm", "projection", "shuffle"):
            if engine != "base":
                continue
            if group == "shuffle" and not src.startswith("sense"):
                continue
            root = RESULT / ("implied/shuffle" if group == "shuffle" else group)
            for ext in ["", "_increment"] if group == "projection" else [""]:
                key = group + ext
                yield key, np.load(root / (src + ext + ".npy"), mmap_mode="r")
        else:
            with np.load(RESULT / group / engine / (src + ".npz")) as f:
                for key in f.files:
                    yield ("direct_" if group == "direct" else "") + key, f[key]


def meta(src):
    c, obs, idx, _ = eligible(src == "sense_full")
    j = c.j.to_numpy()[idx]
    roster = pd.read_csv(CLINICAL / "roster.csv").set_index("j")
    trust = pd.factorize(roster.trust)[0][j]
    block = (c.day.iloc[idx] - c.day.iloc[idx].min()).dt.days.to_numpy() // 14
    return pd.DataFrame(dict(j=j, block=block, trust=trust)), idx, obs[idx]


def run(src, engine, groups, decision=True):
    clinical = src.startswith("sense")
    with np.load(RESULT / engine / (src + ".npz")) as f:
        y, tau, se, window, ids = [f[k] for k in ("y", "tau", "se", "window", "ids")]
    if clinical:
        data, idx, obs = meta(src)
        np.testing.assert_array_equal(idx, ids)
        np.testing.assert_array_equal(obs, y)
    folder = SCORES / src / engine
    folder.mkdir(exist_ok=True, parents=True)
    for name, x in paths(src, engine, groups):
        out = folder / (name + ".parquet")
        if out.exists():
            continue
        direct = name.startswith("direct_")
        bat = decision and clinical and src == "sense"
        dfs = []
        for i in range(0, len(y), 512):
            sl = slice(i, i + 512)
            dfs.append(score(x[sl], y[sl], tau[sl], se[sl], clinical, direct, bat))
        scores = pd.concat(dfs, ignore_index=True)
        assert np.isfinite(scores.to_numpy()).all()
        scores["window"] = window
        if clinical:
            pd.testing.assert_series_equal(
                data.block, scores.window, check_names=False, check_dtype=False
            )
            scores = pd.concat([data, scores], axis=1)
        tmp = out.with_suffix(".tmp")
        scores.to_parquet(tmp, index=False)
        tmp.replace(out)
        if clinical:
            av = scores.groupby("j").mean().mean()
            print(
                src,
                engine,
                name,
                *(
                    round(av.get(k, np.nan), 3)
                    for k in ("step", "peak", "ramp", "time", "duration", "storage", "passage")
                ),
                round(100 * av.get("reduction", np.nan) / av.get("perfect", np.nan), 2),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=sources())
    parser.add_argument("--models", nargs="+", default=["base", "chronos2", "timestral"])
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["pathfm", "shuffle", "projection", "controls", "direct", "alternatives"],
    )
    opt = parser.parse_args()
    t = time.monotonic()
    for model in opt.models:
        for src in opt.tasks:
            run(src, model, opt.groups)
        print(model, "done", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    main()
