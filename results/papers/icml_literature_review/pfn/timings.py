"""Median warm CPU latency for a single hierarchy. The benchmark includes
weight estimation and one point forecast, excludes imports and weight loading.
"""

from timeit import repeat

import numpy as np
import pandas as pd
import torch
from prior import HERE
from reconcile import models, neural, probabilistic, shrink


def main():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    nets = models()
    prob_nets = models(prob=True)
    rows = []
    for p in (10, 50, 100):
        rng = np.random.default_rng(413)
        u = rng.normal(size=(1, 32, p))
        f = rng.normal(size=p)

        def moment():
            x = u[0]
            d = x.sum(1)
            return (d @ x) / (d @ d)

        def projected(m):
            return f - m() * f.sum()

        for name, fn in [
            (
                "CRPS three seeds",
                lambda: probabilistic(u, np.array([[f.sum()]]), prob_nets)[:, 0].mean(0),
            ),
            ("Moment", moment),
            ("MinT shrink", lambda: shrink(u)[0]),
            ("Prior one seed", lambda: neural(u, nets[:1])[0, 0]),
            ("Prior three seeds", lambda: neural(u, nets)[:, 0].mean(0)),
        ]:
            assert abs(projected(fn).sum()) < 1.0e-6
            rep = repeat(lambda: projected(fn), number=120, repeat=5)
            rows.append(
                dict(method=name, nodes=p, history=32, microseconds=np.median(rep) * 1.0e6 / 120)
            )
    d = pd.DataFrame(rows)
    print(d.round(1).to_string(index=False))
    d.to_csv(HERE / "timings.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
