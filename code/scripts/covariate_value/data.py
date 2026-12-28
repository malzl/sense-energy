"""Chronological covariate experiments. Only historical source files are read."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/experiments/covariate_value"
HOSP = ROOT / "results/experiments/hospital_forecast_v2"
FEV = (
    Path.home()
    / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
)


def synthetic(pool, idx, seed):
    """Each trajectory has exactly the spectrum of an independently sampled training trajectory.
    A second draw uses that same spectrum. Donors are sampled with replacement from training only, independently of target date."""
    rng = np.random.default_rng(seed)
    template = np.empty((len(idx), pool.shape[1]), np.float32)
    for j in np.unique(idx):
        loc = np.flatnonzero(idx == j)
        donors = loc[loc < len(pool)]
        template[loc] = pool[rng.choice(donors, len(loc))]
    spec = np.fft.rfft(template.astype("d"))

    def draw():
        phase = np.exp(1j * rng.uniform(0, 2 * np.pi, size=spec.shape))
        phase[:, 0] = 1
        if template.shape[1] % 2 == 0:
            phase[:, -1] = rng.choice([-1, 1], len(idx))
        out = np.fft.irfft(spec * phase, n=template.shape[1])
        np.testing.assert_allclose(np.abs(np.fft.rfft(out)), np.abs(spec), rtol=1e-10, atol=1e-7)
        return out.astype("f")

    return draw(), draw()


def sense(seed=21, design="sparse"):
    """Train and contemporaneous exclusions are sampled per site. All later eligible targets are evaluated."""
    a = np.load(HOSP / "panel.npz")
    t = np.load(HOSP / "inputs/temperature_cases_d01.npz")
    df = pd.read_parquet(HOSP / "cases/d01.parquet")
    sites = pd.read_csv(HOSP / "roster.csv").sort_values("j")
    for key in ("day", "first", "last", "j"):
        assert np.array_equal(df[key].to_numpy(), t[key])
    temp = t["past"]
    truth = a["y"]
    hist = a["hist"]
    ids = df["first"].to_numpy()
    j = df.j.to_numpy()
    assert np.array_equal(temp[ids[:, None] + np.arange(48), j[:, None]], t["future"])
    assert np.array_equal(a["wall"][ids], pd.DatetimeIndex(df.day).as_unit("ns").asi8)
    valid = (
        df.eligible.to_numpy()
        & t["complete"]
        & np.isfinite(truth[ids[:, None] + np.arange(48), j[:, None]]).all(1)
        & (~df.clock_change.to_numpy(bool))
    )
    days = df.day.to_numpy().astype("datetime64[D]").astype(int)
    rng = np.random.default_rng(83298)
    fits = []
    held = []
    for k in range(len(sites)):
        candidates = np.where(valid & (j == k) & (df.split.to_numpy() == "train"))[0]
        if design == "sparse":
            # Random starting offset per site, space targets by >=8 days. No held-out target
            # from that site can enter a training history. Same eligible examples across seeds.
            pools = [candidates[days[candidates] % 8 == u] for u in range(8)]
            choices = [p for p in pools if len(p) >= min(64, max(map(len, pools)))]
            if not choices or len(choices[0]) < 34:
                raise ValueError((k, list(map(len, pools))))
            aidx = rng.permutation(choices[rng.integers(len(choices))])[:64]
            assert np.diff(np.sort(days[aidx])).min() >= 8
            fits.extend(aidx[:32])
            held.extend(aidx[32:])
        elif design == "dense":
            fits.extend(candidates)
            held.extend(np.where(valid & (j == k) & (df.split.to_numpy() == "validation"))[0])
        else:
            raise ValueError(design)
    later = np.flatnonzero(valid & (df.split.to_numpy() == "test"))
    return assemble_sense(
        a,
        sites,
        truth,
        hist,
        temp,
        ids,
        j,
        days,
        np.array(fits),
        np.array(held),
        later,
        seed,
        design,
    )


def assemble_sense(a, sites, truth, hist, temp, ids, j, days, fits, held, later, seed, design):
    ix = np.r_[fits, held, later]
    n = len(fits)
    aj = j[ix]
    ad = days[ix]
    assert len(set(ix)) == len(ix) and max(ad[:n]) < min(days[later]) - 7
    base = ids[ix, None] + np.arange(-336, 48)
    electricity = hist[base, aj[:, None]].copy()
    electricity[:, 336:] = truth[base[:, 336:], aj[:, None]]
    real = temp[base, aj[:, None]]
    fake, redraw = synthetic(real[:n], aj, seed + 965)
    wrong = temp[base - 48 * 28, aj[:, None]]
    constant = np.zeros_like(real)
    weekday = (a["weekday"][base] < 5).astype("f")
    other = synthetic(real[:n], aj, seed + 1342)[0]
    channels = [electricity, real, fake, redraw, wrong, constant, weekday, other]
    # Scale on the complete pre-cutoff series, identical for all forecasts of a site.
    cut = ids[fits].max() + 48
    scale = np.nanmean(np.abs(truth[:cut]), axis=0)[aj]
    group = pd.factorize(sites.trust)[0][aj]
    return finish(channels, 336, n, len(held), aj, ad, group, scale, seed)


def finish(channels, ctx, n, nn, site, day, group, scale, seed):
    X = np.stack(channels, axis=1).astype("f")
    assert np.isfinite(X).all() and np.isfinite(scale).all() and np.min(scale) > 0
    fold = np.repeat([0, 1, 2], [n, nn, len(X) - n - nn])
    assert len(site) == len(fold) and len(X) > n + nn
    return dict(
        X=X,
        ctx=ctx,
        n=n,
        site=site,
        day=day,
        group=group,
        scale=scale.astype("f"),
        fold=fold,
        seed=seed,
    )


def dataset(name, seed):
    if name in ("sparse", "dense"):
        return sense(seed, name)
    from public import public

    return public(name, seed)


if __name__ == "__main__":
    d = sense()
    print(d["X"].shape, np.bincount(d["fold"]), len(set(d["site"])), len(set(d["group"])))
    print("case mean correlations", np.corrcoef(d["X"][:, 1:4].mean(-1).T))
