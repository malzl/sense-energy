"""Chronological equal-support comparisons of forecast corrections. Aggregate outputs only."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pilot
import torch
from chronos.chronos_bolt import ChronosBoltModelForForecasting
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "alignment"))
import calibration  # noqa: E402

OUT = pilot.OUT


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)


def features(base, data):
    raw, _, day = base
    z, e, s = data
    rows = len(raw)
    calendar = np.concatenate(
        [
            np.eye(4)[np.arange(4)][None].repeat(rows, axis=0),
            np.eye(7)[day % 7][:, None].repeat(4, axis=1),
        ],
        axis=-1,
    )
    calendar = unit(calendar)
    h = raw[:, :336].astype("d")
    mu = h.mean(1)
    sd = h.std(1).clip(min=1e-4)
    past = np.zeros((rows, 4, 351))
    for j, t in enumerate(pilot.SLOTS):
        p = 336 + t
        past[:, j, :p] = (raw[:, :p] - mu[:, None]) / sd[:, None]
    norm = unit(past)
    return dict(
        state=z,
        calendar=calendar,
        history=norm,
        history_calendar=unit(np.concatenate([norm, calendar], axis=-1)),
        state_calendar=unit(np.concatenate([z, calendar], axis=-1)),
    )


def corrections(x, y, xt, a, mode, lam):
    gap = 15 - pilot.SLOTS if mode == "lead" else np.zeros(4, dtype=int)
    cuts = np.unique(np.r_[gap, gap + 48])
    out = np.full((len(xt), 4, 48), np.nan)
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        include = (start >= gap) & (stop <= gap + 48)
        subset = np.flatnonzero(include[a])
        d = x[subset, a[subset]]
        y0 = y[
            subset[:, None], a[subset, None], np.arange(start, stop)[None, :] - gap[a[subset], None]
        ]
        b = cho_solve(cho_factor(d.T @ d + lam * np.eye(d.shape[1])), d.T @ y0)
        for k in np.flatnonzero(include):
            sl = slice(start - gap[k], stop - gap[k])
            out[:, k, sl] = xt[:, k] @ b
            if start - gap[k] < 33 and stop - gap[k] > 15:
                assert len(d) == len(x)
    assert np.isfinite(out).all()
    return out


def losses(e, s):
    p = np.asarray([0.15] + [0.1] * 7 + [0.15])
    q = np.sort(e, -1)
    score = (np.abs(q) * p).sum(-1)
    probs = np.cumsum(p)[:-1]
    score -= np.diff(q, axis=-1) @ (probs * (1 - probs))
    return score * s[:, None, None]


def run(src, model):
    train, test = pilot.sample(src)
    later_idx = np.random.default_rng(20261219).permutation(len(test[0]))[:2048]
    test = tuple(v[later_idx] for v in test)
    tr, te = calibration.extract(model, train), calibration.extract(model, test)
    x = features(train, tr)
    xt = features(test, te)
    y = -tr[1][:, :, :, 4]
    baseline = losses(te[1], te[2])
    np.testing.assert_allclose(baseline.mean(-1), calibration.loss(te[1], te[2]), atol=1.0e-10)
    print(src, "forecasts", time.monotonic() - start, flush=True)
    records = []
    for seed in range(4):
        rng = np.random.default_rng([4326, seed])
        signs = rng.random((len(train[0]) // 4, 4)).argsort(axis=1)
        for mix in ("balanced", "early"):
            a = signs.copy()
            if mix == "early":
                a[rng.permutation(len(a))[: round(0.6 * len(a))]] = 0
            a = a.ravel()
            for name in x:
                for lam in [1.0, 0.1, 10.0] if name in ["history_calendar", "state"] else [1.0]:
                    for mode in ("target", "lead"):
                        change = corrections(x[name], y, xt[name], a, mode, lam)
                        sc = losses(te[1] + change[:, :, :, None], te[2])
                        for window, ix in [
                            ("full", np.arange(48)),
                            ("interior", np.arange(15, 33)),
                            ("edges", np.r_[0:15, 33:48]),
                        ]:
                            z = sc[:, :, ix].mean(2)
                            orig = baseline[:, :, ix].mean(2)
                            for b, t in enumerate(pilot.TIMES):
                                records.append(
                                    (
                                        src,
                                        mix,
                                        seed,
                                        name,
                                        lam,
                                        mode,
                                        window,
                                        t,
                                        orig[:, b].mean(),
                                        z[:, b].mean(),
                                    )
                                )
        print(src, seed, time.monotonic() - start, flush=True)
    return pd.DataFrame(
        records,
        columns=[
            "data",
            "mix",
            "seed",
            "model",
            "reg",
            "alignment",
            "window",
            "evaluated",
            "baseline",
            "adjusted",
        ],
    )


def summary(df):
    g = ["data", "mix", "reg", "model", "window"]
    o = df.groupby(g).baseline.mean().to_frame()
    out = df.groupby(g + ["alignment"]).adjusted.mean().unstack().join(o)
    out["gain_from_target"] = 100 * (1 - out.target / out.lead)
    out["gain_from_original"] = 100 * (1 - out.target / out.baseline)
    out.to_csv(OUT / "comparator_summary.csv")
    print(out.query("reg==1 and mix=='balanced'").round(3).to_string())


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(3)
    start = time.monotonic()
    net = ChronosBoltModelForForecasting.from_pretrained(
        "/tmp/sense-icml27-bolt", local_files_only=True
    ).eval()
    frames = []
    for src in ("sense", "uci"):
        frames.append(run(src, net))
        df = pd.concat(frames)
        df.to_csv(OUT / "comparators.csv", index=False)
        summary(df)
