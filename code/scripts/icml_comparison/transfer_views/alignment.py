"""Prediction of off-diagonal gain fractions in one country from regressions in the other."""

from pathlib import Path
import numpy as np
import pandas as pd

OUT = (
    Path(__file__).resolve().parents[4]
    / "results/experiments/icml_comparison/recall/transfer_views"
)


def read(src, mode, table):
    sub = table.query('source==@src and model=="bolt" and mode==@mode')
    frame = sub.pivot(index="train", columns="evaluate", values="gain")
    y = frame.values
    i, j = np.meshgrid(frame.index, frame.columns, indexing="ij")
    a = frame.index.to_numpy()
    files = sorted((OUT / "alignment").glob(f"{src}_{mode}_*.npz"))
    assert len(files) == 20
    arr = np.array([np.load(f)["dot"] for f in files])
    assert np.isfinite(arr).all() and arr.shape == (20, 4, 12, 49)

    def ratio(x):
        own = x[np.arange(len(a)), a]
        assert np.all(own > 0)
        return x / own[:, None]

    t = ratio(y)
    base = ratio(arr[:, 0].mean(0))
    avg = ratio(arr.mean((0, 1)))
    cols = np.column_stack([x.ravel() for x in [i, j, t, base, avg]])
    df = pd.DataFrame(cols, columns="train evaluate observed initial gradient".split())
    df["source"] = src
    df["mode"] = mode
    return df


def design(frame):
    t = frame.train.to_numpy() / 48
    u = frame.evaluate.to_numpy() / 48
    d = np.abs(t - u)
    x = np.column_stack((np.ones(len(t)), t, u, t * t, u * u, d, d**2, d**3, np.exp(-d * 16)))
    return {
        "distance": x,
        "initial": np.column_stack([x, frame.initial]),
        "gradient": np.column_stack([x, frame.gradient]),
        "gradient_only": np.column_stack([np.ones(len(t)), frame.gradient]),
    }


def run():
    table = pd.read_csv(OUT / "matrix.csv")
    data = pd.concat(
        [read(s, m, table) for s in ["sense", "uci"] for m in ["lead", "clock", "aligned"]],
        ignore_index=True,
    )
    data.to_csv(OUT / "gradient_cells.csv", index=False)
    results = []
    for mode in ["lead", "clock", "aligned"]:
        for src in ["sense", "uci"]:
            subset = data[(data["mode"] == mode) & (data.train != data.evaluate)]
            train = subset[subset.source != src]
            test = subset[subset.source == src]
            assert len(train) == len(test) == 576
            for key, x in design(train).items():
                coef = np.linalg.lstsq(x, train.observed.values, rcond=None)[0]
                pred = design(test)[key] @ coef
                err = test.observed.to_numpy() - pred
                results.append(
                    [
                        src,
                        mode,
                        key,
                        np.sqrt(np.mean(err**2)),
                        np.mean(np.abs(err)),
                        np.corrcoef(test.observed, pred)[0, 1],
                    ]
                )
    out = pd.DataFrame(results, columns="target mode features rmse mae correlation".split())
    out.to_csv(OUT / "gradient_prediction.csv", index=False)
    print(out.pivot(index=["target", "mode"], columns="features", values="rmse").round(3))


if __name__ == "__main__":
    run()
