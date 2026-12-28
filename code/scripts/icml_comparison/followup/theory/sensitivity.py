"""Penalty sensitivity and cross-leverage in the balanced design."""

import numpy as np
import pandas as pd
import pilot
from pilot import OUT, TIMES, K, sample, view
from scipy.linalg import cho_factor, cho_solve


def results(source):
    train, _ = sample(source)
    rows = []
    for kind in ["target", "issue"]:
        data = view(train, kind)
        x, y, s, scale = data
        n = len(x) // K
        for seed in range(24):
            rng = np.random.default_rng([4326, seed])
            a = rng.random((n, K)).argsort(axis=1).ravel()
            assigned = x[np.arange(len(y)), a]
            gram = assigned.T @ assigned
            for ridge in [0.1, 1.0, 10.0]:
                chol = cho_factor(gram + ridge * np.eye(x.shape[-1]))
                w = cho_solve(chol, assigned.T @ y)
                infl = cho_solve(chol, assigned.T).T
                lev = np.sum(infl * assigned, axis=1)
                res = (assigned @ w - y) / (1 - lev[:, None])
                for b in range(K):
                    err = x[:, b] @ w - y
                    cross = (x[:, b] * infl).sum(1)
                    deleted = err + res * cross[:, None]
                    np.testing.assert_allclose(err - deleted, -res * cross[:, None], atol=1.0e-12)
                    gain = pilot.loss(deleted, s, scale) - pilot.loss(err, s, scale)
                    for i in range(K):
                        z = a == i
                        rows.append(
                            (
                                source,
                                kind,
                                seed,
                                ridge,
                                TIMES[i],
                                TIMES[b],
                                cross[z].mean(),
                                gain[z].mean(),
                            )
                        )
    return pd.DataFrame(
        rows,
        columns=["data", "alignment", "seed", "ridge", "assigned", "evaluated", "leverage", "gain"],
    )


if __name__ == "__main__":
    df = pd.concat([results(s) for s in ["sense", "uci"]])
    cells = pd.read_csv(OUT / "matrix.csv")
    check = df.query("ridge==1.0").merge(
        cells.query("mix=='balanced'"),
        on=["data", "alignment", "seed", "assigned", "evaluated"],
        validate="one_to_one",
    )
    assert len(check) == 4 * 24 * 16
    np.testing.assert_allclose(check.gain, check.advantage, atol=1.0e-12)
    z = df.query("assigned=='16:30'")
    print(
        z.groupby(["data", "alignment", "ridge", "evaluated"])[["leverage", "gain"]]
        .mean()
        .round(4)
        .to_string()
    )
    df.to_csv(OUT / "sensitivity.csv", index=False)
