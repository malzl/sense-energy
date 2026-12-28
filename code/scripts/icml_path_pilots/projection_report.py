"""Aggregate score diagnostics. No case records or forecasts written."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from projection import project, score

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "results/experiments"
CACHE = EXP / "icml_scout/tomography/cache"
CLINICAL = EXP / "hospital_forecast_v2"
PILOT = EXP / "icml_path_pilots"
DEST = PILOT / "projection"
METRICS = ["marginal", "maximum", "minimum", "combined"]


def run_arrays(q, a, masks, lev, al, y, se, bins):
    proposed = project(q, a, masks, lev, al, bins=bins)
    loss = score(proposed, y)
    loss = {k: v / se for k, v in loss.items()}
    info = proposed["info"]
    loss["sweeps"] = info[:, 2]
    loss["gap"] = np.maximum(info[:, 1], 0) / np.maximum(info[:, 0], 1e-12)
    loss["violation"] = np.full(len(q), proposed["violation"])
    return pd.DataFrame(loss)


def sense_summary(f, c, roster, key, tag, bins):
    j = c.j.to_numpy()
    block = (c.day - c.day.min()).dt.days.to_numpy() // 14
    group = pd.factorize(roster.trust)[0][j]
    _, sj, counts = np.unique(j, return_inverse=True, return_counts=True)
    _, block = np.unique(block, return_inverse=True)
    _, group = np.unique(group, return_inverse=True)
    assert np.unique(j).size == 77 and np.unique(group).size == 18
    w = 1 / counts[sj]
    rng = np.random.default_rng(13371)
    a = rng.exponential(size=(3999, group.max() + 1))
    b = rng.exponential(size=(3999, block.max() + 1))
    vals = f[[m + s for m in METRICS for s in ("_raw", "_fit")]].to_numpy() * 100
    z = np.zeros((a.shape[1], b.shape[1], vals.shape[1]))
    np.add.at(z, (group, block), w[:, None] * vals)
    truth = z.sum((0, 1)) / w.sum()
    sampled = np.einsum("ni,nj,ijk->nk", a, b, z, optimize=True)
    lower = 100 * np.average(f.certificate, weights=w)
    out = []
    for i, metric in enumerate(METRICS):
        raw, fit = truth[2 * i : 2 * i + 2]
        gain = 100 * (1 - fit / raw)
        lo, hi = np.quantile(100 * (1 - sampled[:, 2 * i + 1] / sampled[:, 2 * i]), [0.025, 0.975])
        delta = vals[:, 2 * i] - vals[:, 2 * i + 1]
        q = np.bincount(sj, delta * w)
        r = np.bincount(group, delta * w)
        out.append(
            dict(
                checkpoint=key,
                sample=tag,
                bins=bins,
                cases=len(c),
                pairs=47 * len(c),
                metric=metric,
                raw=raw,
                fit=fit,
                gain=gain,
                lo=lo,
                hi=hi,
                meter_wins=(q > 0).sum(),
                trust_wins=(r > 0).sum(),
                loss_increases=(delta < -1e-9).sum(),
                certified=lower if metric == "combined" else np.nan,
                worst_bound=f.certificate.min() if metric == "combined" else np.nan,
                gap_max=f.gap.max(),
                max_sweeps=f.sweeps.max(),
                violation=f.violation.max(),
            )
        )
    return out


def clinical(family, bins, small=False):
    base = CACHE / (family + "_c8192_test")
    c = pd.read_parquet(base / "cases.parquet")
    j = c.j.to_numpy()
    first = c["first"].to_numpy()
    last = c["last"].to_numpy()
    assert (first - last == 16).all()
    roster = pd.read_csv(CLINICAL / "roster.csv").set_index("j")
    scale = roster.scale_kwh.to_numpy()[j]
    assert (scale > 0).all()
    with np.load(CLINICAL / "panel.npz") as p:
        obs = p["y"][first[:, None] + np.arange(48), j[:, None]]
    full = np.isfinite(obs).all(1)
    common = np.zeros(len(c), bool)
    for k in np.unique(j):
        ix = np.flatnonzero(full & (j == k))
        ix = ix[first[ix].argsort()]
        common[ix] = np.searchsorted(first[ix] + 47, last[ix], side="right") >= 64
    ii = np.flatnonzero(common)
    pilot = np.zeros(len(c), bool)
    pilot[ii[np.linspace(0, len(ii) - 1, 2048).round().astype(int)]] = True
    assert (full.sum(), common.sum()) == (23537, 18535)
    lev, al, mask = [np.load(base / (s + ".npy")) for s in ("levels", "agg_levels", "masks")]
    t = time.monotonic()
    group = []
    offset = 0
    for part in sorted(base.glob("part_*.npz")):
        assert int(part.stem.split("_")[-1]) == offset
        with np.load(part) as z:
            a = z["agg"][:, :47].copy()
            q = z["q"]
        ix = np.arange(offset, offset + len(q))
        sel = (pilot if small else full)[ix]
        pos = ix[sel]
        if len(pos):
            res = run_arrays(q[sel], a[sel], mask[:47], lev, al, obs[pos], scale[pos], bins)
            res.index = pos
            group.append(res)
        offset += len(q)
        if offset % 4096 == 0:
            print(family, bins, offset, round(time.monotonic() - t, 1), flush=True)
    f = pd.concat(group)
    assert len(f) == (pilot.sum() if small else full.sum())
    samples = {"pilot": pilot}
    if not small:
        samples.update(complete=full, eligible=common)
    out = []
    for tag, use in samples.items():
        out += sense_summary(f.loc[np.flatnonzero(use)], c.loc[use], roster, family, tag, bins)
    df = pd.DataFrame(out)
    df.to_csv(DEST / f"sense_{family}_{bins}.csv", index=False)
    print(df.round(7).to_string(index=False), flush=True)


def public(bins):
    rows = []
    for data in sorted((EXP / "icml_scout/public/scores_base").glob("*.csv")):
        source = PILOT / "base" / (data.stem + ".npz")
        with np.load(source) as z:
            sel = {
                k: z[k]
                for k in ("q", "agg", "masks", "levels", "agg_levels", "y", "se", "window", "ids")
            }
        pilot = pd.read_csv(data, usecols=["item"])
        assert np.array_equal(np.unique(pilot.item), sel["ids"])
        for name in ("q", "agg"):
            sel[name].sort(axis=-1)
        f = run_arrays(
            *(sel[k] for k in ("q", "agg", "masks", "levels", "agg_levels", "y", "se")), bins
        )
        mean = f.groupby(sel["window"]).mean().mean()
        print(source.stem, len(f), flush=True)
        for metric in METRICS:
            raw = mean[metric + "_raw"]
            new = mean[metric + "_fit"]
            rows.append(
                dict(
                    task=source.stem,
                    cases=len(f),
                    bins=bins,
                    metric=metric,
                    raw=raw,
                    fit=new,
                    gain=100 * (1 - new / raw) if raw > 0 else np.nan,
                    certificate=mean.certificate if metric == "combined" else np.nan,
                    gap_max=f.gap.max(),
                    max_sweeps=f.sweeps.max(),
                    violation=f.violation.max(),
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST / f"public_{bins}.csv", index=False)
    print(summary.groupby("metric").gain.agg(["count", "median", "mean"]), flush=True)
    assert summary.task.nunique() == 31 and summary.cases.sum() == 4 * 7075


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--target", choices=["base", "large", "public"], nargs="+", default=["base", "large"]
    )
    p.add_argument("--bins", type=int, default=32)
    p.add_argument("--small", action="store_true")
    args = p.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    for target in args.target:
        if target == "public":
            public(args.bins)
        else:
            clinical(target, args.bins, args.small)
