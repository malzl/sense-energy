"""Independent numerical check of the mean sign-flip tail near the nominal cutoff."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from power import ALPHA, DEST, KEY, groups

DRAWS = 2**20
SEED = 493258


def tail_estimate(x):
    """Tilt signs to put the null distribution near the observed signed sum."""
    rng = np.random.default_rng([SEED, len(x)])
    w = np.abs(x) / np.linalg.norm(x)
    observed = x.sum() / np.linalg.norm(x)
    t = brentq(lambda z: w @ np.tanh(z * w) - observed, 0, 100)
    prob = .5 * (1 + np.tanh(t * w))
    log_z = np.sum(np.log(np.cosh(t * w)))
    tol = 4 * np.finfo(float).eps * len(x) * w.sum()
    first = second = 0.
    for _ in range(DRAWS // 2048):
        plus = rng.random((2048, len(x))) < prob
        signed = 2 * (plus @ w) - w.sum()
        keep = signed >= observed - tol
        ratios = np.exp(log_z - t * signed[keep])
        first += ratios.sum()
        second += ratios @ ratios
    p = first / DRAWS
    se = np.sqrt((second / DRAWS - p * p) / (DRAWS - 1))
    return p, se, t


def main():
    table = pd.read_csv(DEST / "power_empirical.csv")
    near = table[(table.mc_lo99 <= ALPHA) & (table.mc_hi99 >= ALPHA)]
    check = near.set_index(KEY).index
    rows = []
    for _, items in sorted(groups().items()):
        for row, x in items:
            if tuple(row[k] for k in KEY) not in check:
                continue
            p, se, tilt = tail_estimate(x)
            rows.append(dict(**row, draws=DRAWS, tilted_p=p, mc_se=se, tilt=tilt))
            print(rows[-1], flush=True)
    assert len(rows) == len(check)
    pd.DataFrame(rows, columns=KEY + ["draws", "tilted_p", "mc_se", "tilt"]).to_csv(
        DEST / "power_tail.csv", index=False)


if __name__ == "__main__":
    main()
