"""Seasonal ARIMA with weekly differences, one order for all sites, chosen on validation.

(p,0,q)(0,1,Q) with a season of 336 half-hours. Coefficients minimise the
conditional sum of squares at each site over the estimation period. The order
minimises the mean absolute error of daily issues in February and March 2025.
Quantiles come from validation errors, exactly as for LightGBM and the
benchmark's seasonal autoregression, which is order (1,0,0)(0,1,0) here.

    python sarima.py fit      coefficients and validation errors of each order
    python sarima.py score    test scores of the chosen order and of (1,0,0)(0,1,0)
"""

import itertools
import json
import os
import sys

import numpy as np
from data import PRIVATE, daily_issues
from numba import njit
from scipy.optimize import minimize

from models import P, bins, calibrate, dataset, sample  # isort: skip

SEASON = 336
ORDERS = [dict(p=p, q=q, Q=Q) for p, q, Q in itertools.product([1, 2, 3, 4, 5], [0, 1], [0, 1])]
BASE = dict(p=1, q=0, Q=0)


@njit(cache=True)
def innovations(w, ar, ma, sma, start):
    e = np.zeros(len(w))
    for t in range(start, len(w)):
        v = w[t]
        for i in range(len(ar)):
            v -= ar[i] * w[t - 1 - i]
        e[t] = v - ma * e[t - 1] - sma * e[t - SEASON] - ma * sma * e[t - SEASON - 1]
    return e


@njit(cache=True)
def project(y, w, e, ar, ma, sma, u, n):
    """Conditional mean for y[u:u+n] from readings before u."""
    k = SEASON + 1
    ww, ee, yy = np.zeros(k + n), np.zeros(k + n), np.zeros(k + n)
    ww[:k], ee[:k], yy[:k] = w[u - k : u], e[u - k : u], y[u - k : u]
    for t in range(k, k + n):
        v = ma * ee[t - 1] + sma * ee[t - SEASON] + ma * sma * ee[t - SEASON - 1]
        for i in range(len(ar)):
            v += ar[i] * ww[t - 1 - i]
        ww[t] = v
        yy[t] = yy[t - SEASON] + v
    return yy[k:]


def unpack(x, o):
    return x[: o["p"]], x[o["p"]] if o["q"] else 0.0, x[-1] if o["Q"] else 0.0


class Sarima:
    def __init__(self, a, order):
        self.a, self.o = a, order
        tr, te = a["split"][:2]
        self.y = (a["hist"] / a["scale"]).astype("d")
        self.w = np.zeros_like(self.y)
        self.w[SEASON:] = self.y[SEASON:] - self.y[:-SEASON]
        self.par, self.e = [], np.zeros_like(self.w)
        first = 2 * SEASON + 4
        for j in range(self.y.shape[1]):
            w = self.w[tr - first : te, j].copy()

            def loss(x, w=w):
                e = innovations(w, *unpack(x, order), first)
                return np.mean(e[first:] ** 2) * 1e3

            x0 = np.r_[0.7, np.zeros(order["p"] - 1), [0.0] * order["q"], [-0.5] * order["Q"]]
            box = [(-1.9, 1.9)] * order["p"] + [(-0.98, 0.98)] * (order["q"] + order["Q"])
            fit = minimize(loss, x0, method="L-BFGS-B", bounds=box)
            self.par.append(fit.x)
            self.e[:, j] = innovations(self.w[:, j].copy(), *unpack(fit.x, order), first)

    def point(self, u, j, n=384):
        ar, ma, sma = unpack(self.par[j], self.o)
        return project(self.y[:, j], self.w[:, j], self.e[:, j], ar, ma, sma, u, n)

    def validation(self):
        a, total = self.a, np.zeros((77, 2))
        for b in daily_issues(a, *a["split"][2:4]):
            t = np.arange(b, b + 336)
            ok = (t < a["split"][3]) & (a["clock"][t] == a["clock"][b - 1])
            for j in np.flatnonzero(a["ok"][b]):
                err = abs(self.point(b, j, 336) - a["y"][t, j] / a["scale"][j])[ok]
                total[j] += np.isfinite(err).sum(), np.nansum(err)
        return 100 * (total[:, 1] / total[:, 0]).mean()

    def calibrate(self):
        """Quantiles of validation errors by site and lead group, relative to the last week."""
        a = self.a
        u, j, t = sample(a, *a["split"][2:4], 220000, 20262)
        week = a["week"][u, j] / a["scale"][j]
        f = np.array([self.point(x, s, h + 1)[-1] for x, s, h in zip(u, j, t - u, strict=True)])
        self.q = calibrate((u, j, t), (a["y"][t, j] / a["scale"][j] - f) / week, 77, True)

    def forecast(self, b):
        a = self.a
        h = np.arange(336)
        k = bins(a, b, None, b + h)
        out = np.stack([self.point(b, j, 336) for j in range(77)])[..., None]
        out = out + self.q[:, k] * (a["week"][b] / a["scale"])[:, None, None]
        return np.maximum(out, 0).astype("f")


def name(o):
    return f"({o['p']},0,{o['q']})(0,1,{o['Q']})"


def main(task, part=0, of=1):
    a = dataset()
    folder = PRIVATE / "sarima"
    folder.mkdir(exist_ok=True, mode=0o700)
    if task == "fit":
        for o in ORDERS[part::of]:
            if (folder / f"p{o['p']}q{o['q']}Q{o['Q']}.json").exists():
                continue
            m = Sarima(a, o)
            mae = m.validation()
            par = np.array(m.par)
            out = dict(o, name=name(o), validation_mae_pct=mae, median=np.median(par, 0).tolist())
            (folder / f"p{o['p']}q{o['q']}Q{o['Q']}.json").write_text(json.dumps(out))
            print(name(o), round(mae, 3), np.median(par, 0).round(3), flush=True)
        return
    from testscore import run, week

    runs = [json.loads(p.read_text()) for p in folder.glob("*.json")]
    assert len(runs) == len(ORDERS)
    best = min(runs, key=lambda r: r["validation_mae_pct"])
    for key, o in [("sarima_base", BASE), ("sarima", {k: best[k] for k in "pqQ"})][part::of]:
        m = Sarima(a, o)
        m.calibrate()
        print(key, name(o), week(run(key, a, m.forecast)), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    assert len(P) == 103
    main(sys.argv[1], *map(int, sys.argv[2:4]))
