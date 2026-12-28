"""CRPS for excess above a recent reference level, using all forecast dates."""

import numpy as np
from combine_paths import assign, crps, exact, report, smooth
from streams import LEVELS, hospital, public, quantiles


def evaluate(g):
    ix = g["subset"]
    n = g["path"].shape[1]
    obs = g["y"][ix]
    m = obs.shape[-1]
    x = g["path"]
    q = g["q"][ix]
    values = quantiles(q, n)
    low = int(np.argmin(np.abs(LEVELS - 0.05)))
    high = int(np.argmin(np.abs(LEVELS - 0.95)))
    clipped = np.clip(values, q[..., low][:, None], q[..., high][:, None])
    past = g["recent"][ix]
    assert past.shape == (len(obs), 16, m)

    def target(y):
        return np.stack([np.abs(np.diff(y, axis=-1)).max(-1), y.max(-1)], -1)

    cuts = np.quantile(target(past), 0.9, axis=1)
    target0 = target(obs)

    def excess(y):
        return np.maximum(y - cuts[:, None], 0)

    out = {}

    def add(name, p):
        if g["source"] == "SENSE":
            p = p.clip(min=0)
        t = target(p)
        s = crps(t, target0)
        a = crps(excess(t), excess(target0[:, None])[:, 0])
        out[name] = dict(ramp=s[:, 0], peak=s[:, 1], ramp_excess=a[:, 0], peak_excess=a[:, 1])

    add("PathFM", x)
    for name, q in [("Full", values), ("Trimmed", clipped)]:
        add(name + " ranks", assign(x, q[:, :, :m]))
        add(name + " exact", exact(x, q[:, :, :m]))
        add(name + " smooth", smooth(x, q, g["M"], 4.0))
    return dict(
        name=g["name"],
        source=g["source"] + "_tails",
        group=g["group"],
        dates=g["dates"][ix],
        metrics=out,
        draws=n,
    )


if __name__ == "__main__":
    report([evaluate(g) for g in public()])
    report([evaluate(g) for g in hospital()])
