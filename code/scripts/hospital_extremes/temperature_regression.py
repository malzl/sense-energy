"""Transparent reference for the scenarios: one linear model per site with separate slopes for heat and cold.

It uses the inputs and samples of LightGBM with the calendar, and adds the mean temperature of the 24 hours
around the target: degrees above 16 and above 20 deg C, and below 12 and below 4 deg C, each minus its mean in
the week before the issue, because the target is demand relative to that week. The slopes differ between night,
morning, afternoon and evening. Residuals of the validation period give the quantiles, as for LightGBM.
"""

import numpy as np
from features import design
from frozen import values
from grid import H, P
from models import bins, calibrate, sample

KNOTS = [(1, 16), (1, 20), (-1, 12), (-1, 4)]


class Regression:
    def __init__(self, a):
        from sklearn.linear_model import Lasso
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.a = a
        slots = np.arange(len(a["hist"]))
        runs = (a["utcslot"] - 16) // 48
        view = dict(wall=a["wall"], slotutc=a["utcslot"], cov=dict(temp=a["w"]["temp"]))
        past = np.nan_to_num(values(view, "temp", slots, runs), nan=10.0)
        total = np.vstack([np.zeros((1, 77)), past.cumsum(0, dtype=float)])
        day = past.copy()
        day[48:] = (total[48:-1] - total[:-49]) / 48  # mean of the 24 h before each half-hour
        self.week = []
        for sign, knot in KNOTS:
            z = np.maximum(sign * (day - knot), 0)
            c = np.vstack([np.zeros((1, 77)), z.cumsum(0, dtype=float)])
            w = np.zeros_like(z)
            w[336:] = (c[336:-1] - c[:-337]) / 336
            self.week.append(w)
        tr, te, val, ve = a["split"][:4]
        train, valid = sample(a, tr, te, 320000, 20261), sample(a, val, ve, 220000, 20262)
        x, z = self.features(*train), self.features(*valid)
        y = [a["y"][t, j] / a["week"][u, j] for u, j, t in (train, valid)]
        self.fits, p = [], np.zeros(len(z))
        for s in range(77):
            i, k = train[1] == s, valid[1] == s
            m = make_pipeline(StandardScaler(), Lasso(alpha=0.002, max_iter=3000)).fit(
                x[i], y[0][i]
            )
            if k.any():  # some sites have no readings in the validation period
                p[k] = m.predict(z[k])
            self.fits.append(m)
        self.q = calibrate(valid, y[1] - p, 77, True)

    def features(self, u, j, t):
        a = self.a
        base = np.nan_to_num(np.column_stack(list(design(a, u, j, t, "calendar").values())))
        T, run = a["w"]["temp"], a["run"][u]
        step = a["utcslot"][t] - 48 * run
        first = a["utcslot"][u] - 48 * run
        mean = 0
        for shift, w in [(-24, 0.125), (-12, 0.25), (0, 0.25), (12, 0.25), (24, 0.125)]:
            s = np.clip(step + shift, first, 12 * (T.shape[2] - 1))
            lo, hi = s // 12, (s + 11) // 12
            c = T[run, j, lo]
            mean = mean + w * (c + (T[run, j, hi] - c) * (s % 12) / 12)
        part = a["slot"][t] // 12
        out = [base]
        for (sign, knot), week in zip(KNOTS, self.week, strict=True):
            d = np.maximum(sign * (mean - knot), 0) - week[u, j]
            out += [np.where(part == k, d, 0)[:, None] for k in range(4)]
        return np.hstack(out).astype("f")

    def forecast(self, b, offsets):
        assert list(offsets) == [0]
        a = self.a
        j, h = np.indices((77, H)).reshape(2, -1)
        t = np.minimum(b + h, a["split"][-1] - 1)
        u = np.full(len(j), b)
        x = self.features(u, j, t)
        point = np.concatenate([self.fits[s].predict(x[j == s]) for s in range(77)])
        q = (point[:, None] + self.q[j, bins(a, u, j, t)]) * (a["week"][u, j] / a["scale"][j])[
            :, None
        ]
        return np.maximum(q, 0).reshape(1, 77, H, len(P))
