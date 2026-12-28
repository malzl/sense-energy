"""Calendar identification using forecasts of non-seasonal electricity changes."""

import numpy as np
import pandas as pd

from dates import norm
from electricity import DEST, OUT, SOURCES, historical, prepare


def describe(name, src, space, sample, corr, n_weeks, n_series):
    # corr[series, forecast week, candidate week]. The correct candidate lies
    # on the diagonal of the last axes. The extra 52 columns predate all inputs.
    assert corr.shape == (n_series, n_weeks, n_weeks + 52)
    if sample == "average_correlation":
        corr = corr.mean(0, keepdims=True)
    ix = np.arange(n_weeks)
    actual = corr[:, ix, ix]
    same = corr[:, :, :n_weeks]
    archive = corr[:, :, n_weeks:]
    rank = (same >= actual[..., None] - 1e-10).sum(-1)
    rank53 = 1 + (archive >= actual[..., None] - 1e-10).sum(-1)
    # Exclude an evaluation decoy if its observations occur in the model input.
    gap = ix[:, None] - ix[None, :]
    eligible = (gap <= 0) | (gap > 3)
    rank_clean = (eligible & (same >= actual[..., None] - 1e-10)).sum(-1)
    wrong = (same.sum(-1) - actual) / (n_weeks - 1)
    return dict(
        name=name, source=src, transform=space, sample=sample, n=actual.size,
        n_weeks=n_weeks, rho=actual.mean(), other=wrong.mean(), gap=(actual-wrong).mean(),
        top=(rank == 1).sum(), top_clean=(rank_clean == 1).sum(),
        top53=(rank53 == 1).sum(), top5_53=(rank53 <= 5).sum(),
        median_rank53=np.median(rank53), mean_rank53=rank53.mean(),
    )


def evaluate(name, pred, target, series, cohorts):
    out = []
    for src, (n, weeks) in SOURCES.items():
        idx = series == src
        x = pred[idx].reshape(weeks, n, 56)
        y = target[idx].reshape(weeks, n, 56)
        seasonal, archive = cohorts[src]
        scale = seasonal.mean(axis=-1, keepdims=True)
        assert (scale > 0).all()
        pool = np.concatenate([y, archive], axis=0)
        for space in ("changes", "adjusted", "centred"):
            if space == "centred":
                # This diagnostic is applied only after inference. Means across
                # all weeks are invariant to any relabelling of the candidates.
                u = x - x.mean(0)
                v = np.concatenate([y-y.mean(0), archive-archive.mean(0)], axis=0)
            else:
                centre = seasonal if space == "adjusted" else 0
                u, v = x-centre, pool-centre
            p = norm(np.diff(u[..., 8:]))
            t = norm(np.diff(v[..., 8:]))
            assert p.shape == (weeks, n, 47)
            corr = np.einsum("wth,vth->twv", p, t)
            for sample in ["series", "average_correlation"]:
                out.append(describe(name, src, space, sample, corr, weeks, n))
            # As in the single wind farm, aggregate the trajectories before
            # differencing. Divide by the early series means to put all regions
            # on a comparable scale, without information from the evaluation.
            a = norm(np.diff((u/scale).mean(1)[..., 8:]))
            b = norm(np.diff((v/scale).mean(1)[..., 8:]))
            out.append(describe(name, src, space, "panel", (a @ b.T)[None], weeks, 1))
    return out


def run():
    d = prepare()
    cohorts = {}
    for src in SOURCES:
        early, archive, _ = historical(src)
        seasonal = early.reshape(26, -1, 56, 3).mean(axis=(0, 3), dtype=float)
        cohorts[src] = (seasonal, archive.reshape(52, -1, 56, 3).mean(3, dtype=float))
    actual = d["y"]
    # Weekly persistence at two weeks is available even after replacing 48 h.
    original = d["x"].reshape(570, 128, 3).mean(2, dtype=float)
    predictions = {"lag14": original[:, -112:-56], "lag7": original[:, -56:]}
    reference = pd.read_csv(OUT / "proenfo_losses.csv")
    for path in sorted(DEST.glob("electricity-*.npz")):
        name = path.stem.removeprefix("electricity-")
        model, grid, hrs = name.rsplit("-", 2)
        p = np.load(path)["forecast"]
        if hrs == "0":
            r = {"raw": 1, "r3": 3, "t1": 0}[grid]
            old = reference[(reference.model == model) & (reference.factor == r)]
            for k in ["series", "source", "issue"]:
                np.testing.assert_array_equal(old[k], d[k])
            np.testing.assert_allclose(np.mean(abs(p-actual), 1), old.mae, atol=1e-6)
        predictions[name] = p
    rows = []
    for key, p in predictions.items():
        rows.extend(evaluate(key, p, actual, d["source"], cohorts))
    scores = pd.DataFrame(rows)
    scores.to_csv(DEST / "electricity.csv", index=False, float_format="%.8g")
    for sample in ["series", "panel"]:
        a = scores[(scores["sample"] == sample) & (scores["transform"] == "adjusted")]
        print(sample, a.groupby("name")[["n", "top", "top_clean", "top53", "top5_53"]].sum())
    print(scores.query("sample=='panel' and transform=='adjusted' and name.str.contains('r3')")[
        ["name", "source", "n", "rho", "other", "top", "top53", "median_rank53"]
    ].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
