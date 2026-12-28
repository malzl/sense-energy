"""Study F: LightGBM trained at one forecast origin and backtested at two. CPU only.

    python trees.py uci 0      # one panel, one repetition; finished fits are skipped
    FOLDS=0,1 python trees.py uci 0 large_both      # some folds or arms only, to share the work
"""

import os
import sys
import time

import design as D
import lightgbm as lgb
import numpy as np
import pandas as pd

OUT = D.OUT / "trees"
ARMS = {
    "default": dict(params=dict(num_leaves=31, learning_rate=0.1), rounds=100, stop=False, origins=("early",)),
    "large": dict(params=dict(num_leaves=255, learning_rate=0.05), rounds=1500, stop=True, origins=("early",)),
    "large_midnight": dict(params=dict(num_leaves=255, learning_rate=0.05), rounds=1500, stop=True, origins=("late",)),
    "large_both": dict(params=dict(num_leaves=255, learning_rate=0.05), rounds=1500, stop=True, origins=("early", "late")),
}
MISS = {"early": D.LAG, "late": 0}
WEEK = 336


def panel(src):
    """Eligible days as in the other studies, with 14 days of readings before each target (NaN allowed)."""
    x, sc, j, g, day = D.electricity(src)
    d = D.panel(src)
    raw, ends = d["x"], d["ends"]
    dates = pd.date_range("2012-01-01", periods=raw.shape[1] // D.H)
    dow, doy = dates.dayofweek.to_numpy(), dates.dayofyear.to_numpy()
    first = (ends[0] + D.LAG) // 48 - D.YEAR
    at = (first + day)[:, None] * 48 + np.arange(-2 * WEEK - 48, D.H)
    pad = max(0, -at.min())
    long = np.pad(raw, [(0, 0), (pad, 0)], constant_values=np.nan)[j[:, None], at + pad]
    assert np.array_equal(long[:, -399:], x)
    cal = np.stack([dow[first + day], np.minimum((doy[first + day] - 1) // 30.5, 11), j], 1)
    return long.astype("f"), sc, j, g, day, cal


def features(long, cal, miss):
    """48 rows per target. Every value is divided by the mean of the 336 readings before 16:30."""
    n, end = len(long), long.shape[1] - D.H - miss
    unit = long[:, -D.H - D.LAG - WEEK : -D.H - D.LAG].mean(1).clip(1e-6)
    z = long / unit[:, None]
    slots = np.arange(D.H)
    start = z.shape[1] - D.H
    same = [z[:, start - 48 * k + slots] for k in range(1, 8)]  # 1 to 7 days before the target day
    known = start - 48 + slots < end
    recent = np.where(known, same[0], same[1])
    cols = [recent, *same[1:]]
    for shift in (0, WEEK):
        e = end - shift
        cols += [np.broadcast_to(z[:, e - k : e].mean(1)[:, None], (n, D.H)) for k in (4, 12, 48)]
    cols.append(np.broadcast_to(z[:, [end - 1]], (n, D.H)))
    cols += [np.broadcast_to(c, (n, D.H)) for c in (slots[None], *cal.T[:, :, None])]
    return np.stack(cols, -1).astype("f").reshape(n * D.H, -1), z[:, start:].reshape(-1), unit


def rows(days):
    return (days[:, None] * D.H + np.arange(D.H)).ravel()


def bank(feats, y, ix, cfg, par, ref=None):
    """LightGBM data for the given rows, once per training origin of the arm."""
    a = np.concatenate([feats[o][0][ix] for o in cfg["origins"]])
    return lgb.Dataset(a, np.tile(y[ix], len(cfg["origins"])), reference=ref, categorical_feature=[a.shape[1] - 1],
                       params=par)


def main(src, rep, arms):
    OUT.mkdir(parents=True, exist_ok=True)
    long, sc, _, _, day, cal = panel(src)
    feats = {k: features(long, cal, m) for k, m in MISS.items()}
    y, unit = feats["early"][1:]
    grp = D.groups(day, rep)
    for fold in map(int, os.getenv("FOLDS", "0,1,2,3,4").split(",")):
        for arm in arms:
            path = OUT / f"{src}-{arm}-{rep}-{fold}.npz"
            if path.exists():
                continue
            cfg, tic = ARMS[arm], time.monotonic()
            train, test = D.split(day, grp, fold)
            val = np.zeros(len(day), bool)
            if cfg["stop"]:
                near, val = D.split(day, grp, (fold + 1) % D.FOLDS)
                train &= near
                assert not (train & val).any() and not (val & test).any()
            par = dict(objective="l1", num_threads=1, seed=881205 + 10 * rep + fold, verbosity=-1,
                       deterministic=True, force_row_wise=True, **cfg["params"])
            t, v = rows(np.flatnonzero(train)), rows(np.flatnonzero(val))

            data = bank(feats, y, t, cfg, par)
            kw = {}
            if cfg["stop"]:
                kw = dict(valid_sets=[bank(feats, y, v, cfg, par, data)], callbacks=[lgb.early_stopping(50, verbose=False)])
            net = lgb.train(par, data, cfg["rounds"], **kw)
            use = net.best_iteration or cfg["rounds"]
            err = np.stack([np.abs(net.predict(feats[o][0], num_iteration=use, num_threads=1) - y)
                            .reshape(-1, D.H).mean(1) * unit * 100 / sc for o in ("early", "late")], 1)
            assert np.isfinite(err).all()
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, err=err.astype("f"), train=train, test=test, val=val, trees=use)
            tmp.replace(path)
            g = [100 * (1 - err[m, 1].mean() / err[m, 0].mean()) for m in (train, test)]
            print(path.stem, "days", train.sum(), "trees", use, "in-sample benefit", round(g[0], 2),
                  "held-out benefit", round(g[1], 2), round(time.monotonic() - tic, 1), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:] or list(ARMS))
