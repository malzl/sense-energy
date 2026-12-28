"""The linear reference with all weather variables: temperature_regression.Regression plus the 24-hour means of irradiance,
humidity, wind speed (also times degrees below 12 deg C) and rain around the target, each minus its mean in the week before
the issue, with separate slopes for four parts of the day."""

import numpy as np
from frozen import values
from temperature_regression import Regression

MORE = {"sun_mean": 100, "humidity_mean": 0.1, "wind_mean": 1, "rain_mean": 1}


class RichRegression(Regression):
    def __init__(self, a):
        slots = np.arange(len(a["hist"]))
        runs = (a["utcslot"] - 16) // 48
        view = dict(wall=a["wall"], slotutc=a["utcslot"], cov={k: a["ifs"][k] for k in MORE})
        self.before = {}
        for k in MORE:
            x = values(view, k, slots, runs)
            x = np.where(np.isfinite(x), x, np.nanmean(x, 0))
            c = np.vstack([np.zeros((1, 77)), x.cumsum(0, dtype=float)])
            w = np.zeros_like(x)
            w[336:] = (c[336:-1] - c[:-337]) / 336
            self.before[k] = w
        super().__init__(a)

    def around(self, z, u, j, t, k):
        """Mean over the 24 hours around the target, from the forecast of the issue."""
        a = self.a
        run = a["run"][u]
        step = a["utcslot"][t] - 48 * run
        first, last = a["utcslot"][u] - 48 * run, z.shape[2] - 1
        mean = 0
        for shift, w in [(-24, 0.125), (-12, 0.25), (0, 0.25), (12, 0.25), (24, 0.125)]:
            s = np.clip(step + shift, first, 12 * last)
            lo, hi = s // 12, (s + 11) // 12
            c = (
                z[run, j, hi]
                if k in ("sun_mean", "rain_mean")
                else z[run, j, lo] + (z[run, j, hi] - z[run, j, lo]) * (s % 12) / 12
            )
            mean = mean + w * c
        return mean

    def features(self, u, j, t):
        a = self.a
        out, part = [super().features(u, j, t)], a["slot"][t] // 12
        for k, unit in MORE.items():
            d = (self.around(a["ifs"][k], u, j, t, k) - self.before[k][u, j]) / unit
            out += [np.where(part == p, d, 0)[:, None] for p in range(4)]
        cold = np.maximum(12 - self.around(a["w"]["temp"], u, j, t, "temp"), 0)
        d = cold * (self.around(a["ifs"]["wind_mean"], u, j, t, "wind_mean") - 4) / 10
        out += [np.where(part == p, d, 0)[:, None] for p in range(4)]
        return np.hstack(out).astype("f")
