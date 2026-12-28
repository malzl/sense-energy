import sys
from pathlib import Path

import numpy as np
import pandas as pd
from peak_spans import gap as gap
from scipy.special import ndtri

A = Path("results/experiments/clinical_review")
sys.path.insert(0, str(A / "checks"))
from forecast_timing import GRID, MODELS, TAU, V2, interpolate, panel, timing  # noqa: E402
from forecast_timing import score as time_score  # noqa: E402
from high_peaks import crps13  # noqa: E402

with np.load(V2 / "panel.npz") as a:
    y = a["y"].reshape(-1, 48, 77).transpose(0, 2, 1).astype(float)
    clock = a["clock_change"][::48].astype(bool)
    date = pd.DatetimeIndex(a["day"][::48])
r = pd.read_csv(V2 / "roster.csv").sort_values("j")
valid = np.isfinite(y).all(2) & ~clock[:, None]
acute = np.flatnonzero(r.acute)


def mass(z, k):
    b = np.c_[np.zeros(len(z)), np.cumsum(z, axis=1)]
    return b[:, k:] - b[:, :-k]


def select(z):
    ok = np.isclose(z, z.max(1, keepdims=True), rtol=0, atol=1e-12)
    return ok / ok.sum(1, keepdims=True)


def score(S, z):
    return (S * z).sum(1)


def setup(early):
    if early:
        df = pd.read_parquet(V2 / "inputs/confirm.parquet")
        df["d"] = df["first"] // 48
        df["slotday"] = (df.day - pd.Timestamp("2024-06-01")).dt.days
        df = df[df.slotday < 364]
        sub = df.loc[np.load(A / "dependence/earlier_peak_forecasts.npz")["case"]]
        scale = np.nanmean(y[date < "2024-05-31"], axis=(0, 2))
    else:
        _, df, sub = panel()
        scale = r.scale_kwh.to_numpy()
    start = pd.Timestamp(2024 if early else 2025, 6, 1)
    path = "confirm_d01" if early else "d01"
    fc = np.load(V2 / "forecasts" / path / (MODELS["issued temperature"] + ".npy"), mmap_mode="r")
    return df, sub, scale, start, fc


OUT = Path(__file__).resolve().parent


def cases(early, model="issued temperature"):
    df, sub, scale, start, fc = setup(early)
    if model != "issued temperature":
        assert not early
        fc = np.load(V2 / "forecasts/d01" / (MODELS[model] + ".npy"), mmap_mode="r")
    for j in range(77):
        f = df[(df.j == j) & ~df.clock_change & df.observed.eq(48)].sort_values("d")
        d = f.d.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        t = np.flatnonzero(end >= 28)
        a = end[t, None] + np.arange(-28, 0)
        assert np.all(d[a] <= d[t, None] - 2)
        assert set(f.index[t]) == set(sub.index[sub.j == j])
        q = np.maximum(fc[f.index].astype(float), 0)
        err = (y[d, j] - q[..., 6]) / np.maximum(0.01 * scale[j], q[..., 11] - q[..., 1])
        rank = err[a].transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1)

        assert np.isfinite(q).all()
        hist = y[valid[:, j] & (date < start), j]
        mean = hist.mean()
        trial = y[d[t], j]
        assert mean > 0 and (trial >= 0).all()
        assert np.all(np.diff(q[t], axis=2) >= -1e-8)
        meta = pd.DataFrame(
            {
                "j": j,
                "b": f.slotday.to_numpy()[t] // 14,
                "day": f.slotday.to_numpy()[t],
                "week": date[d[t]].dayofweek,
                "acute": r.acute.iloc[j],
            }
        )
        yield meta, q[t] / mean, rank, trial / mean, y[d[a], j] / mean, mean / scale[j], hist / mean


def assemble(q, rank, extend=False):
    u = interpolate(GRID, TAU, q)
    if extend:
        u[:, :, -1] += (
            (q[:, :, -1] - q[:, :, -2])
            * (ndtri(GRID[-1]) - ndtri(0.95))
            / (ndtri(0.95) - ndtri(0.90))
        )
    return np.take_along_axis(u, rank, axis=-1).transpose(0, 2, 1)


def variants(q, rank, old, j):
    rng = np.random.default_rng(413 + j)
    flat = np.broadcast_to(np.arange(28), rank.shape)
    yield "common", assemble(q, flat)
    yield "independent", assemble(q, rng.permuted(flat, axis=-1))
    shuf = rng.permuted(flat[:, ::12, :], axis=-1)
    yield "six_hour", assemble(q, np.take_along_axis(rank, shuf.repeat(12, axis=1), axis=-1))
    # Rolling Gaussian copula. Mix the 28 historical normal-score residuals with random iid normal coefficients.
    # This samples from their empirical correlation without inverting a singular matrix.
    norm = ndtri(GRID)[rank]
    z = norm @ rng.normal(size=(len(q), 28, 28))
    yield "gaussian", assemble(q, z.argsort(-1).argsort(-1))
    yield "whole_day", assemble(q, rank)
    yield "tail", assemble(q, rank, True)
    # All three are forecasts from past data, with no access to the target.
    yield "levels", assemble(q, old.transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1))
    yield "recent", old


def sample_crps(paths, obs):
    m = paths.shape[1]
    return np.abs(paths - obs[:, None]).mean(axis=1) - np.einsum(
        "nm...,m->n...", np.sort(paths, axis=1), 2 * np.arange(m) + 1 - m
    ) / (m * m)


def diagnostics(paths, obs, factor, k=8, c=0.10):
    true = gap(obs, k)
    relief = np.minimum(true / c, 1)
    forecast = gap(paths, k)
    time = timing(paths.transpose(0, 2, 1)).mean(2)
    window = mass(time, k)
    value = np.minimum(forecast / c, 1).mean(1)
    peak = paths.max(2)
    q = interpolate(TAU, GRID, np.sort(peak, axis=1))
    sel = select(value)
    tie = select(np.where(select(window) > 0, value, -1))
    return dict(
        peak=100 * factor * crps13(obs.max(1), q),
        peak_empirical=100 * factor * sample_crps(peak, obs.max(1)),
        time=time_score(time, timing(obs)),
        gap=100 * sample_crps(np.minimum(forecast, c), np.minimum(true, c)).mean(1),
        hit=100 * score(select(window), mass(timing(obs), k)),
        hit_policy=100 * score(select(window), relief),
        break_ties=100 * score(tie, relief),
        unlimited=100 * score(select(forecast.mean(1)), relief),
        policy=100 * score(sel, relief),
        predicted=100 * value.max(1),
    )


class Paired:
    def __init__(self, g):
        block = g.b.to_numpy()
        ids, j = np.unique(g.j, return_inverse=True)
        tr = pd.factorize(r.trust.to_numpy()[ids])[0]
        self.idx = block * len(ids) + j
        self.nb = block.max() + 1
        self.m = len(ids)
        self.w = np.random.default_rng(413).exponential(size=(3999, self.nb))
        wt = np.random.default_rng(1324).exponential(size=(len(self.w), tr.max() + 1))[:, tr]
        self.wt = wt / wt.sum(1, keepdims=True)
        self.n = self.table(np.ones(len(g)))
        self.coef = self.wt / (self.w @ self.n)

    def table(self, v):
        return np.bincount(self.idx, weights=v, minlength=self.nb * self.m).reshape(self.nb, self.m)

    def compare(self, v):
        z = self.table(v)
        draws = ((self.w @ z) * self.coef).sum(1)
        return [
            (z.sum(0) / self.n.sum(0)).mean(),
            *np.quantile(draws, [0.025, 0.975]),
            (z.sum(0) > 0).sum(),
        ]


def report(meta, arrays, refs):
    out = []
    for group, mask in [("all", np.ones(len(meta), bool)), ("acute", meta.acute.to_numpy())]:
        p = Paired(meta[mask])
        for method, scores in arrays.items():
            for metric, values in scores.items():
                for ref in refs:
                    if ref not in arrays or metric not in arrays[ref]:
                        continue
                    a = np.asarray(values)[mask]
                    delta = a - np.asarray(arrays[ref][metric])[mask]
                    d, lo, hi, n = p.compare(delta)
                    out.append(
                        dict(
                            group=group,
                            N=len(delta),
                            method=method,
                            metric=metric,
                            ref=ref,
                            mean=(p.table(a).sum(0) / p.n.sum(0)).mean(),
                            diff=d,
                            low=lo,
                            high=hi,
                            positive=n,
                        )
                    )
    return pd.DataFrame(out)


def evaluate():
    from collections import defaultdict

    for early in [False, True]:
        tables = defaultdict(list)
        meta = []
        for m, q, rank, obs, old, scale, _hist in cases(early):
            meta.append(m)
            for name, paths in variants(q, rank, old, int(m.j.iloc[0])):
                if name not in ["recent", "tail"]:
                    if name == "common":
                        margins = paths
                    np.testing.assert_allclose(np.sort(paths, axis=1), margins, rtol=0, atol=0)
                tables[name].append(pd.DataFrame(diagnostics(paths, obs, scale)))
        g = pd.concat(meta, ignore_index=True)
        assert len(g) == (23640 if early else 21240)
        a = {
            name: pd.concat(parts, ignore_index=True).to_dict("series")
            for name, parts in tables.items()
        }
        out = report(g, a, ["whole_day", "independent"])
        print(
            early,
            out.query('ref=="whole_day" & group=="all"')
            .pivot(index="method", columns="metric", values="mean")
            .round(4)
            .to_string(),
            flush=True,
        )
        out.to_csv(OUT / ("development.csv" if early else "test.csv"), index=False)


if __name__ == "__main__":
    evaluate()
