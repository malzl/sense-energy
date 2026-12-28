"""Measure discretisation cost against the original piecewise linear quantile functions."""

import numpy as np
import pandas as pd
from numba import njit
from projection_report import CACHE, CLINICAL, DEST, METRICS


@njit
def integrated(q, p, obs):
    """Integrate the pinball loss twice over uniform probability for each curve."""
    z = np.zeros(len(obs))
    for k in range(len(obs)):
        for t in range(obs.shape[1]):
            y = obs[k, t]
            a, x = 0.0, q[k, t, 0] * 1.0
            for j in range(len(p) + 1):
                b = p[j] * 1.0 if j < len(p) else 1.0
                v = q[k, t, j] * 1.0 if j < len(p) else x
                w = b - a
                value = (a + w * 0.5) * (y - x) - (a * 0.5 + w / 3) * (v - x)
                if y <= x:
                    value += 0.5 * (x + v) - y
                elif y < v:
                    value += 0.5 * (v - y) ** 2 / (v - x)
                z[k] += 2 * w * value
                a, x = b, v
    return z / obs.shape[1]


def calculate(model):
    cache = CACHE / (model + "_c8192_test")
    cases = pd.read_parquet(cache / "cases.parquet")
    scale = pd.read_csv(CLINICAL / "roster.csv").scale_kwh.to_numpy()
    step = cases["first"].to_numpy()
    site = cases.j.to_numpy()
    with np.load(CLINICAL / "panel.npz") as p:
        obs = p["y"][step[:, None] + np.arange(48), site[:, None]]
    full = np.isfinite(obs).all(1)
    ok = np.zeros(len(site), bool)
    for s in np.unique(site):
        ix = np.flatnonzero(full & (site == s))
        ix = ix[step[ix].argsort()]
        ok[ix] = np.searchsorted(step[ix] + 47, cases["last"].to_numpy()[ix], side="right") >= 64
    ii = np.flatnonzero(ok)
    use = np.zeros(len(site), bool)
    use[ii[np.linspace(0, len(ii) - 1, 2048).round().astype(int)]] = True
    assert (full.sum(), ok.sum(), use.sum()) == (23537, 18535, 2048)
    p = np.load(cache / "levels.npy")
    a = np.load(cache / "agg_levels.npy")
    output = np.empty((len(site), 4))
    off = 0
    for part in sorted(cache.glob("part_*.npz")):
        assert int(part.stem.split("_")[-1]) == off
        with np.load(part) as f:
            q = f["q"]
            agg = f["agg"][:, :47]
        sl = slice(off, off + len(q))
        y = obs[sl]
        x = integrated(q, p, y)
        m = integrated(agg[:, :, 1], a, np.maximum(y[:, 1:], y[:, :-1]))
        s = integrated(agg[:, :, 2], a, np.minimum(y[:, 1:], y[:, :-1]))
        output[sl] = (
            100 * np.column_stack([x, m, s, (48 * x + 47 * (m + s)) / 142]) / scale[site[sl], None]
        )
        off += len(q)
    assert off == len(site)
    rows = []
    for bins in [32, 64]:
        info = pd.read_csv(DEST / f"sense_{model}_{bins}.csv")
        for sample, mask in [("complete", full), ("eligible", ok), ("pilot", use)]:
            if sample not in info["sample"].to_numpy():
                continue
            avg = pd.DataFrame(output[mask], columns=METRICS).groupby(site[mask]).mean().mean()
            for row in info[info["sample"] == sample].itertuples():
                raw = avg[row.metric]
                rows.append(
                    dict(
                        model=model,
                        bins=bins,
                        sample=sample,
                        target=row.metric,
                        reference=raw,
                        discrete=row.raw,
                        projected=row.fit,
                        discrete_penalty=100 * (row.raw / raw - 1),
                        projected_penalty=100 * (row.fit / raw - 1),
                    )
                )
    return rows


if __name__ == "__main__":
    df = pd.DataFrame(calculate("base") + calculate("large"))
    print(df.query("target == 'combined'").round(6).to_string(index=False), flush=True)
    df.to_csv(DEST / "discretisation.csv", index=False)
