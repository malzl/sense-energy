"""Transparent historical baseline for the public evaluations, without a pretrained model."""

import sys

import numpy as np
import pandas as pd
from data import ROOT, TAU, prepare


def panel(domain, early):
    a = np.load(ROOT.parent / "icml_public" / (domain + ".npz"), allow_pickle=False)
    y = a["y"].astype(float)
    dates = pd.DatetimeIndex(a["dates"])
    assert (
        len(dates) == len(y)
        and y.shape[2] == 48
        and np.all(np.diff(dates.values) == np.timedelta64(1, "D"))
    )
    groups = pd.factorize(a["groups"])[0]
    if domain == "electricity":
        train_start = dates.searchsorted("2013-01-01")
        test_start = dates.searchsorted("2014-01-01")
    elif domain == "redset":
        train_start, test_start = 30, 60
    else:
        train_start, test_start = len(y) // 3, len(y) * 2 // 3
    assert 29 <= train_start < test_start < len(y)
    start, stop = (train_start, test_start) if early else (test_start, len(y))
    weekend = np.asarray(dates.dayofweek >= 5)
    for j in range(y.shape[1]):
        valid = np.isfinite(y[:, j]).all(1) & (y[:, j] >= 0).all(1)
        ix = np.flatnonzero(valid)
        # Scale fixed from history before both evaluation periods, excluding D-1.
        scale = y[ix[ix < train_start - 1], j].mean()
        assert scale > 0
        target = []
        dates_all = []
        by_type = []
        for d in ix[(ix >= start) & (ix < stop)]:
            avail = ix[ix <= d - 2][-28:]
            if len(avail) < 28:
                continue
            same = avail[weekend[avail] == weekend[d]]
            if len(same) < 3:
                continue
            target.append(d)
            dates_all.append(avail)
            by_type.append(same)
        if not target:
            continue
        obs = y[target, j] / scale
        old = y[np.stack(dates_all), j] / scale
        q = np.stack([np.quantile(y[days, j] / scale, TAU, axis=0).T for days in by_type])
        # Exact empirical distribution over the matching day type, represented by repeated
        # profiles only when they divide 28. Otherwise use a fixed 28-point midpoint sample.
        pooled = np.stack(
            [
                y[dd[np.floor((np.arange(28) + 0.5) * len(dd) / 28).astype(int)], j] / scale
                for dd in by_type
            ]
        )
        alt = old
        meta = pd.DataFrame(
            {
                "j": j,
                "cluster": groups[j],
                "day": target,
                "b": (np.asarray(target) - start) // 14,
                "week": dates[target].dayofweek,
            }
        )
        yield meta, obs, old, pooled, alt, q


if __name__ == "__main__":
    for dataset in sys.argv[1:]:
        for early in [True, False]:
            prepare(dataset, panel(dataset, early), early)
