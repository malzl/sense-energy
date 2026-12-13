# ruff: noqa: E402
# Configure the numerical libraries or the path to the study code before imports.
"""Compare direct calibrated daily maxima with the paper's historical-rank forecasts.

Run with .venv/bin/python -B code/scripts/hospital_weather_mc/peak_reference.py
after evaluate.py. Reconstruct the donor histories before applying the weather mask.
Outputs are aggregate only. A positive change in CRPS favours the reference.
"""

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import sys

import numpy as np
import pandas as pd
from response import DAY, LEVELS, OUT, ROOT, TEST, V2, crps13
from scipy.special import ndtri

PAPER = ROOT / "results/papers/clinical_forecasting"
sys.path.insert(0, str(PAPER / "hierarchy"))
from _paths import interpolate

DEST = OUT / "peak_reference"
N_DAYS = len(DAY) - DAY.get_loc(TEST)
SHAPE = (N_DAYS, 77)
METRICS = ("crps", "coverage", "width", "bias", "crps_kwh")
ARCHIVE = {"calendar": "large_c32768_flag", "temperature": "large_c32768_temp"}
EXPERIMENT = ("mean", "raw", "ecc_q", "ecc_r9996")


def scores(y, q, scale):
    """All inputs in kWh. Scores share the original paper's fixed pre-test scale."""
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= -1e-10).all()
    loss = crps13(y, q)
    return np.column_stack(
        (
            100 * loss / scale,
            100 * ((q[:, 1] <= y) & (y <= q[:, 11])),
            100 * (q[:, 11] - q[:, 1]) / scale,
            100 * (q[:, 6] - y) / scale,
            loss,
        )
    )


def historical(scale):
    """Recover the two historical-rank series in clinical_forecasting/analysis/peaks.py."""
    c = pd.read_parquet(V2 / "cases/d01.parquet")
    c = c[c.split.eq("test") & c.eligible].reset_index(drop=True)
    t = c["first"].to_numpy()[:, None] + np.arange(48)
    with np.load(V2 / "panel.npz") as p:
        y = p["y"][t, c.j.to_numpy()[:, None]].astype(float)
    days = (c.day - TEST).dt.days.to_numpy()
    full = ~c.clock_change & c.observed.eq(48)
    assert not c.duplicated(["j", "day"]).any()
    obs = np.full(SHAPE, np.nan)
    obs[days[full], c.j[full]] = y[full].max(1)
    arrays = {k: np.load(V2 / f"forecasts/d01/{m}.npy", mmap_mode="r") for k, m in ARCHIVE.items()}
    curves = {k: np.full((*SHAPE, len(METRICS)), np.nan) for k in arrays}
    levels = (np.arange(28) + 0.5) / 28
    for j, g in c[full].groupby("j"):
        ids = g.sort_values("day").index.to_numpy()
        d = days[ids]
        end = np.searchsorted(d, d - 2, side="right")
        take = np.flatnonzero(end >= 28)
        donors = end[take, None] + np.arange(-28, 0)
        assert (d[donors] <= d[take, None] - 2).all()
        for label, arr in arrays.items():
            q = np.maximum(0, arr[ids].astype(float))
            z = (y[ids] - q[..., 6]) / np.maximum(0.01 * scale[j], q[..., 11] - q[..., 1])
            order = z[donors].transpose(0, 2, 1).argsort(axis=-1, kind="stable")
            ranks = order.argsort(axis=-1)
            marginals = interpolate(levels, LEVELS, q[take])
            paths = np.take_along_axis(marginals, ranks, axis=-1)
            peak = interpolate(LEVELS, levels, np.sort(paths.max(axis=1), axis=-1))
            curves[label][d[take], j] = scores(obs[d[take], j], peak, scale[j])
    return curves, obs


def direct(scale, obs):
    """Recreate each calibrated forecast using the frozen pre-test parameters."""
    pars = pd.read_csv(OUT / "fit.csv").query("target == 'peak'").set_index("name")
    with np.load(OUT / "moments.npz") as m, np.load(OUT / "response.npz") as a:
        ix = m["ix"]
        if ix.dtype == bool:
            ix = np.flatnonzero(ix)
        np.testing.assert_array_equal(m["d"], a["grid"][ix])
        np.testing.assert_array_equal(m["j"], a["j"][ix])
        use = a["test"][ix] & np.isfinite(a["truth"][ix, 48])
        idx = ix[use]
        d, j = m["d"][use] - DAY.get_loc(TEST), m["j"][use]
        assert (d >= 0).all() and len(np.unique(d * 77 + j)) == len(j)
        base = a["conversion"][idx] * scale[j] / 100
        y = obs[d, j]
        np.testing.assert_allclose(y, a["truth"][idx, 48] * base, rtol=1e-12)
        offset, u = a["offset"][idx, 48], a["spread"][idx, 48]
        out = {}
        for label in EXPERIMENT:
            location, spread = m[label][use, 4, :].T
            shift, b, c = pars.loc[label, ["offset", "residual_scale", "spread_factor"]]
            mu = offset + location + shift * u
            sigma = np.hypot(u * b, spread * c)
            q = np.maximum(0, mu[:, None] + sigma[:, None] * ndtri(LEVELS)) * base[:, None]
            out[label] = np.full((*SHAPE, len(METRICS)), np.nan)
            out[label][d, j] = scores(y, q, scale[j])
    return out


def summarise(curves, keep, cohort):
    """Resample 14-day calendar blocks together across sites, including missing dates."""
    starts = np.arange(0, N_DAYS, 14)
    nb = len(starts)
    weights = np.random.default_rng(413).multinomial(nb, np.full(nb, 1 / nb), 3999)
    counts = weights @ np.add.reduceat(keep.astype(int), starts, axis=0)
    valid = (counts > 0).all(1)
    info = dict(
        cohort=cohort,
        site_days=keep.sum(),
        sites=keep.any(0).sum(),
        days=keep.any(1).sum(),
        draws=valid.sum(),
    )
    assert info["sites"] == 77
    result = []
    for label, cube in curves.items():
        assert np.isfinite(cube[keep]).all()
        row = dict(model=label, **info)
        for i, metric in enumerate(METRICS):
            v = np.where(keep, cube[..., i], 0)
            at_site = v.sum(0) / keep.sum(0)
            draws = weights[valid] @ np.add.reduceat(v, starts, axis=0)
            row[metric] = at_site.mean()
            row[metric + "_lo"], row[metric + "_hi"] = np.quantile(
                (draws / counts[valid]).mean(1), [0.025, 0.975]
            )
            if metric == "crps":
                row["sites_below_zero"] = (at_site < 0).sum()
        result.append(row)
    return pd.DataFrame(result).set_index("model")


def main():
    scale = pd.read_csv(V2 / "roster.csv").sort_values("j").scale_kwh.to_numpy()
    archive, obs = historical(scale)
    experiment = direct(scale, obs)
    a = np.isfinite(archive["temperature"][..., 0])
    b = np.isfinite(experiment["raw"][..., 0])
    assert a.sum() == 21240 and b.sum() == 21322
    for group, mask in [(archive, a), (experiment, b)]:
        for curve in group.values():
            np.testing.assert_array_equal(np.isfinite(curve[..., 0]), mask)
    original = summarise(archive, a, "paper")
    pre = (
        pd.read_csv(PAPER / "analysis/site_peaks.csv")
        .query("method == 'historical'")
        .set_index("model")
    )
    fields = [k for k in pre.columns if k != "method"]
    np.testing.assert_allclose(original[fields], pre.loc[original.index, fields], atol=6e-9, rtol=0)
    direct_scores = summarise(experiment, b, "experiment")
    pre = (
        pd.read_csv(OUT / "scores.csv")
        .query("target == 'peak' and version == 'calibrated'")
        .set_index("method")
    )
    np.testing.assert_allclose(
        direct_scores[["crps", "coverage", "site_days", "days", "sites"]],
        pre.loc[direct_scores.index, ["crps", "cover", "cases", "dates", "sites"]],
        atol=1e-9,
        rtol=0,
    )
    curves = {**archive, **experiment}
    matched = summarise(curves, a & b, "matched")
    differences = {
        label: z - archive["temperature"] for label, z in curves.items() if label != "temperature"
    }
    paired = summarise(differences, a & b, "matched")
    paired["reference"] = "temperature"
    np.testing.assert_allclose(
        paired.crps, matched.loc[paired.index, "crps"] - matched.loc["temperature", "crps"]
    )
    DEST.mkdir(parents=True, exist_ok=True)
    scores_all = pd.concat([original, direct_scores, matched]).drop(columns="sites_below_zero")
    scores_all.to_csv(DEST / "scores.csv", float_format="%.10f")
    paired.rename(columns={"sites_below_zero": "win_sites"}).to_csv(
        DEST / "paired.csv", float_format="%.10f"
    )
    print(scores_all[["cohort", "site_days", "sites", "days", "crps", "coverage", "bias"]])
    print(paired[["crps", "crps_lo", "crps_hi", "sites_below_zero", "draws"]])


if __name__ == "__main__":
    main()
