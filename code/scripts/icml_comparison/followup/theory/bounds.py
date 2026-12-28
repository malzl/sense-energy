"""Assignment sensitivity of two-task comparisons, scaled CRPS units."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "results/experiments/icml_comparison"
OUT = BASE / "followup/theory"


def radius(c, alpha=0.05, m=1):
    return np.linalg.norm(c) * np.sqrt(0.5 * np.log(2 * m / alpha))


def pct(cells, s):
    a, b, c, d = cells
    return 100 * (2 * s - 1) * (b * c - a * d) / ((s * a + (1 - s) * c) * (a + c))


def envelope(cells, r, s):
    al, bl, cl, dl = np.maximum(cells - r, 0)
    au, bu, cu, du = cells + r
    low = bl * cl - au * du
    high = bu * cu - al * dl
    lo = (al * s + (1 - s) * cl) * (al + cl)
    hi = (au * s + (1 - s) * cu) * (au + cu)
    if lo == 0:
        return (-np.inf, np.inf)
    vals = [100 * (2 * s - 1) * num / den for num, den in product([low, high], [lo, hi])]
    return min(vals), max(vals)


def checks():
    # Allow dependence on all assignments, including a common product term.
    for n in range(2, 10):
        signs = np.array(list(product([-1, 1], repeat=n)))
        d = signs * 0.75 + 0.3 * signs[:, ::-1] + 0.65 * signs.prod(1)[:, None] * signs
        x = signs * d
        g = x.mean(1)
        f = np.arange(len(signs))
        delta = np.stack([x - x[f ^ (1 << (n - i - 1))] for i in range(n)], 1)
        c = np.max(abs(delta), axis=0).sum(axis=1) / n
        assert np.allclose(g.mean(), np.abs(0.75) + 0.3 * (n % 2) / n)
        assert np.max(abs(delta.mean(axis=-1)) - c) < 1e-10
        assert g.var() <= np.sum(c * c) / 4 + 1e-10
        assert np.mean(abs(g - g.mean()) > radius(c)) <= 0.05
        assert np.allclose((x - 0.75 - 0.3 * (signs * signs[:, ::-1])).mean(1).var(), 0.65**2)
    rng = np.random.default_rng(92)
    for _ in range(1000):
        cells = rng.uniform(1, 8, size=4)
        r = rng.uniform(0, 0.8)
        alt = cells + r * rng.uniform(-1, 1, size=4)
        s = rng.uniform()
        a, b, c, d = alt
        val = 100 * ((s * b + (1 - s) * d) / (s * a + (1 - s) * c) - (b + d) / (a + c))
        assert np.isclose(val, pct(alt, s))
        lo, hi = envelope(cells, r, s)
        assert lo - 1e-9 <= val <= hi + 1e-9


def report():
    table = pd.read_csv(
        ROOT / "results/papers/icml_forecast_audit/replication/tables/study_seeds.csv"
    )
    rows = []
    for src in ["sense", "uci"]:
        record = table.query(
            "data==@src and condition=='original' and epoch==16 and share==70"
        ).iloc[0]
        with np.load(BASE / f"recall/grid_{src}_tiny_718_50.npz") as data:
            losses = data["cr_16"]
            d = (np.diff(losses, axis=2)[:, 0] - np.diff(losses, axis=2)[:, 1]).ravel() / 2
            n = len(d)
            x = d * (1.0 - 2.0 * data["bit"])
            g = x.mean()
            assert np.isclose(g, record.g)
        a, b, c, d0 = cells = record[["aa", "ab", "ba", "bb"]].to_numpy(dtype=float)
        assert np.isclose(pct(cells, 0.7), record["shift"])
        margin = (b * c - a * d0) / sum(cells)
        rg = radius(np.full(n, 2 / n))
        rc = radius(np.full(n, 1 / n), m=4)
        rows.append(
            dict(
                data=src,
                n=n,
                g=g,
                rms_cap_zero_spill_limit=g / rg,
                uniform_cap_radius_floor=rg * max(abs(d)),
                cell_radius_required=margin,
                cell_scale_limit=margin / rc,
                cell_radius_floor=rc * np.ptp(losses),
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "bounds.csv", index=False)


if __name__ == "__main__":
    checks()
    report()
