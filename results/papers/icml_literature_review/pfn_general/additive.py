"""Transfer the additive error construction from synthetic training to SENSE.

Each member is the current median forecast plus the signed error (outcome
minus median) for one completed earlier day. One donor day supplies all 48
slots, nine sums and nine maxima. As in training the input draws may be
negative. We clip final hospital predictions at zero, then recompute all
summaries for path forecasts. Standalone direct forecasts do not impose
joint coherence.

In additive.csv, "Bottom up", "Direct", "Learned" and the analytic rules
use additive errors. "Current 8" and "Current 64" use Chronos forecast
quantiles without a past error correction. "Ranks" indicates the original
quantile construction with ranks from eight past forecasts. Positive gain
means the learned additive model has lower CRPS than the named method.
Each reference is evaluated on the same set of clinical site days.
"""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from base_forecasts import LEVELS, expand, percentiles
from experiments import crps, extra, primary, run, tabulate, weights
from path_model import HERE, load
from streams import CACHE, V2, arrange, quantiles

N = 8
INTERVALS = [(0, 48), (0, 24), (12, 36), (24, 48), (0, 8), (10, 18), (20, 28), (30, 38), (40, 48)]
M = np.stack([(np.arange(48) >= a) & (np.arange(48) < b) for a, b in INTERVALS]).astype(float)
R, T = M.shape


def origins():
    cases = pd.read_parquet(CACHE / "cases.parquet")
    assert (cases["first"] - cases["last"] == 16).all()
    sites = pd.read_csv(V2 / "roster.csv").set_index("j")
    archived = np.load(CACHE / "masks.npy")
    k = [np.flatnonzero((archived == m).all(1))[0] for m in M]
    lv = np.load(CACHE / "levels.npy")
    lq = np.abs(lv[None] - LEVELS[:, None]).argmin(-1)
    np.testing.assert_allclose(lv[lq], LEVELS)
    np.testing.assert_allclose(np.load(CACHE / "agg_levels.npy"), LEVELS)
    q = np.full((len(cases), T + 2 * R, len(LEVELS)), np.nan, dtype="f")
    for f in sorted(CACHE.glob("part_*.npz")):
        a = int(f.stem.split("_")[-1])
        with np.load(f) as d:
            raw = d["q"][:, :, lq]
            agg = d["agg"][:, k]
            q[a : a + len(raw)] = np.concatenate([raw, agg[:, :, 0], agg[:, :, 1]], axis=1)
    assert np.isfinite(q).all()
    q.sort(axis=2)
    with np.load(V2 / "panel.npz") as panel:
        readings = panel["y"][
            cases["first"].to_numpy()[:, None] + np.arange(T), cases.j.to_numpy()[:, None]
        ].astype(float)
    eligible = cases[cases.observed.eq(T) & ~cases.clock_change]
    for site, g in eligible.groupby("j", sort=True):
        g = g.sort_values("day")
        first = g["first"].to_numpy()
        last = g["last"].to_numpy()
        stop = np.searchsorted(first + T - 1, last, side="right")
        # Retain exactly the original evaluation panel, including the 28-day minimum.
        t = np.flatnonzero(stop >= 28)
        donors = stop[t, None] + np.arange(-N, 0)
        assert (first[donors] + T - 1 <= last[t, None]).all()
        scale = sites.loc[site, "scale_kwh"]
        y = readings[g.index] / scale
        forecasts = q[g.index].astype(float) / scale
        truth = expand(y, M)
        median = forecasts[:, :, np.flatnonzero(LEVELS == 0.5).item()]
        z = median[t, None] + (truth - median)[donors]
        ranks = arrange(forecasts[t], percentiles(truth, forecasts)[donors], N)
        dates = (g.day.iloc[t] - pd.Timestamp("2025-06-01")).dt.days.to_numpy()
        yield dict(
            z=z, ranks=ranks, y=y[t], q=forecasts[t], dates=dates, group=sites.loc[site, "trust"]
        )


def direct(z):
    return np.concatenate(
        [z[:, :, :T], z[:, :, T : T + 1] / T, z[:, :, T + R : T + R + 1]], axis=-1
    ).clip(min=0)


@torch.inference_mode()
def evaluate(g, nets):
    available = np.ones(T + R * 2, bool)
    paths = run(g["z"], M, available, nets, True)
    ranked = run(g["ranks"], M, available, nets, False)
    for name in ("Bottom up", "Learned", "Full day", "Projection"):
        paths["Ranks " + name] = ranked[name]
    paths = {k: v.clip(min=0) for k, v in paths.items()}
    values = {k: primary(v) for k, v in paths.items()}
    values["Direct"] = direct(g["z"])
    values["Current 8"] = direct(g["ranks"])
    values["Current 64"] = direct(quantiles(g["q"], 64))
    y = primary(g["y"])
    more = extra(g["y"])
    scores = {}
    for k, v in values.items():
        loss = crps(v, y)
        scores[k] = dict(
            combined=loss @ weights(T),
            step=loss[:, :T].mean(1),
            sum=loss[:, T],
            peak=loss[:, T + 1],
        )
        if k in paths:
            unseen = crps(extra(paths[k]), more)
            scores[k].update(unseen_max=unseen[:, 0], unseen_mean=unseen[:, 1], ramp=unseen[:, 2])
    return dict(group=g["group"], dates=g["dates"], metrics=scores)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    nets = load()
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda g: evaluate(g, nets), origins()))
    assert len(rows) == 77 and sum(len(g["dates"]) for g in rows) == 21240
    table = tabulate(rows, "SENSE", N, "Full", False).drop(columns="best_path_rule")
    table["variant"] = "Additive"
    ref = table[table.method == "Ranks Bottom up"].set_index("metric").relative_to_BU
    table["relative_to_rank_BU"] = 100 * table.relative_to_BU / table.metric.map(ref)
    old = HERE / "SENSE_results.csv"
    if old.exists():
        full = pd.read_csv(old)
        full = full[(full.history == N) & full.variant.eq("Full") & ~full.matched]
        # Independent reconstruction of the original quantile inputs and dates.
        for key in ["Learned", "Projection", "Full day", "Bottom up", "Direct", "Direct 64"]:
            name = {"Direct": "Current 8", "Direct 64": "Current 64"}.get(key, "Ranks " + key)
            a = table[table.method == name].set_index("metric").relative_to_rank_BU
            b = full[full.method == key].set_index("metric").relative_to_BU
            np.testing.assert_allclose(a, b.loc[a.index], atol=2e-6, rtol=0)
    table.to_csv(HERE / "additive.csv", index=False, float_format="%.9g")
    print(
        table.pivot(index="method", columns="metric", values="relative_to_rank_BU")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
