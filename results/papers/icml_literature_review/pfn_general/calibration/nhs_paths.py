"""Cross-model comparison, 1,540 SENSE site-days with fixed PathFM draws."""

import numpy as np
from combine_paths import assign, crps, exact
from evaluate import diagnostic, report, summary
from optimality.certificate import pairwise
from streams import LEVELS, Q13, hospital, quantiles


def one(g):
    idx = g["subset"]
    n = g["path"].shape[1]
    y = g["y"][idx]
    x = g["path"]
    q = g["q"][idx, :48]
    full = quantiles(q, n, LEVELS)
    capped = full.clip(q[:, None, :, 3], q[:, None, :, -4])
    weather = quantiles(g["mixed"][idx], n, Q13)
    paths = {"native": x}
    for key, v in [("full", full), ("cap", capped), ("weather", weather)]:
        paths[key + "_rank"] = assign(x, v)
        paths[key + "_penalty"] = exact(x, v)
        paths[key + "_pairs"] = pairwise(x, paths[key + "_penalty"], lam=4, sweeps=2)
    paths = {k: p.clip(min=0) for k, p in paths.items()}

    def scores(p):
        d = summary(p, y, more=True)
        for t in (2, 4, 8, 16, 24, 48):

            def target(x):
                return np.abs(np.diff(x[..., :t], axis=-1)).max(-1, keepdims=True)

            d["first_" + str(t)] = crps(target(p), target(y))[:, 0]
        np.testing.assert_allclose(d["first_48"], d["ramp"], atol=1.0e-12, rtol=1.0e-12)
        return d

    return dict(
        n=len(idx),
        family=g["group"],
        dates=g["dates"][idx],
        metrics={k: scores(p) for k, p in paths.items()},
        diag={k: diagnostic(p, y) for k, p in paths.items()},
    )


if __name__ == "__main__":
    report(
        [one(g) for g in hospital()],
        ["native", "full_rank", "cap_rank", "weather_rank", "full_penalty"],
        "nhs_cross",
    )
