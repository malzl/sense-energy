"""Further probes at fixed marginals, including an alternative SENSE forecast."""

import numpy as np
from combine_paths import assign, crps, exact, primary, report, weights
from scipy.special import ndtri
from streams import Q13, hospital, public, quantiles


def assess(g, weather=False):
    ix = g["subset"]
    n = g["path"].shape[1]
    y = g["y"][ix]
    m = y.shape[-1]
    x = g["path"]
    if weather:
        q = quantiles(g["mixed"][ix], n, Q13)
        pit = g["w_pit"][ix, -n:]
    else:
        q = quantiles(g["q"][ix], n)[:, :, :m]
        pit = g["pit"][ix, -n:, :m]
    rng = np.random.default_rng(413)
    r = pit + rng.uniform(-1e-8, 1.0e-8, size=q.shape)
    methods = {
        "Ranks": assign(x, q),
        "Historical": assign(r, q),
        "Independent": assign(rng.normal(size=q.shape), q),
        "Equal ranks": q,
        "PathFM": x,
    }
    z = rng.normal(size=q.shape)
    for rho in [0.6, 0.9, 0.98]:
        a = z.copy()
        for j in range(1, m):
            a[:, :, j] = rho * a[:, :, j - 1] + np.sqrt(1 - rho**2) * z[:, :, j]
        methods[f"AR {rho}"] = assign(a, q)
    # A Gaussian copula estimated from normal scores of previous ranks.
    std = ndtri((r.argsort(1).argsort(1) + 0.5) / n)
    methods["Gaussian copula"] = assign(rng.normal(size=(len(q), n, n)) @ std, q)
    for lam in [0.0, 1.0, 4.0, 16.0, 64.0]:
        methods[f"Exact {lam:g}"] = exact(x, q, lam)
    np.testing.assert_array_equal(methods["Exact 0"], methods["Ranks"])
    del methods["Exact 0"]

    def targets(t):
        d = np.diff(t, axis=-1)
        a = np.abs(d)
        two = np.abs(t[..., 2:] - t[..., :-2])
        return np.stack(
            [a.max(-1), d.max(-1), -d.min(-1), two.max(-1), a.mean(-1), a.argmax(-1)], -1
        )

    results = {}
    for name, p in methods.items():
        if name != "PathFM":
            np.testing.assert_array_equal(np.sort(p, axis=1), q)
        if g["source"] == "SENSE":
            p = p.clip(min=0)
        s = crps(primary(p), primary(y))
        t = crps(targets(p), targets(y))
        results[name] = dict(
            combined=s @ weights(m),
            step=s[:, :m].mean(-1),
            peak=s[:, -1],
            total=s[:, -2],
            ramp=t[:, 0],
            rise=t[:, 1],
            fall=t[:, 2],
            two_step=t[:, 3],
            variation=t[:, 4],
            time=t[:, 5],
        )
    return dict(
        name=g["name"],
        source=g["source"] + ("_weather" if weather else "_stress"),
        group=g["group"],
        metrics=results,
        dates=g["dates"][ix],
        draws=n,
    )


if __name__ == "__main__":
    report([assess(g) for g in public()])
    data = list(hospital())
    report([assess(g) for g in data])
    report([assess(g, True) for g in data])
