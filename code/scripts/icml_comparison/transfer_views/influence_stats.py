"""Direct estimate and calibrations on a different dataset. Save aggregate results only."""

import numpy as np
import pandas as pd
from dual import D
from transfer import split


def read(src):
    out = []
    for r in range(4):
        held = 0
        batch = []
        for i in range(5):
            with np.load(D / "influence" / f"{src}_{r}_{i}.npz") as f:
                idx, loss, dot = f["idx"], f["cr"].astype(float), f["dot"].astype(float)
                assert np.array_equal(f["epochs"], [0, 4, 8, 12])
                a, b, c, s = split(len(loss), r, i)
                assert a[idx].all() and len(set(idx)) == 96
                with np.load(D / "arrange" / f"{src}_bolt_{r}_{i}.npz") as z:
                    np.testing.assert_allclose(z["cr"][:, :, 0, 0], loss, atol=2e-5, rtol=2e-5)
                held += loss * c[:, None]
                batch.append((idx, loss[idx], dot.sum(0) * 4 * 1e-5 / 128))
        for idx, train, grad in batch:
            out.append((train, grad, held[idx] - train))
    return [np.stack(z) for z in zip(*out, strict=True)]


def features(x):
    train, grad, gain = x
    delay = np.broadcast_to(np.linspace(0, 1, 16), gain.shape)
    time = [delay, delay**2, delay**3, 1 - np.exp(-delay * 5)]
    # The intercept is constrained to zero at zero delay.
    record = time + [train[:, :, :1] * delay, train[:, :, :1] - train]
    more = record + [grad[:, :, :1] * delay, grad[:, :, :1] - grad]
    return {
        key: np.stack(z, axis=-1)
        for key, z in zip(["time", "loss", "loss_and_gradient"], [time, record, more], strict=True)
    }


def difference(x):
    return x[:, :, :1] - x


def rmse(x):
    return np.sqrt(np.mean(x**2))


def run():
    data = {s: read(s) for s in ["sense", "uci"]}
    rows = []
    cells = []
    for src, (_train, grad, gain) in data.items():
        other = data["uci" if src == "sense" else "sense"]
        true = difference(gain)
        pred = {"zero": np.zeros_like(true), "direct": difference(grad)}
        z = features(other)
        for k, test in features(data[src]).items():
            a = z[k].reshape(-1, test.shape[-1])
            coef = np.linalg.lstsq(a, difference(other[2]).ravel(), rcond=None)[0]
            pred[k] = test @ coef
        per = gain.mean((0, 1))
        proxy = grad.mean((0, 1))
        assert per[0] > 0 and proxy[0] > 0
        for k, estimate in pred.items():
            error = estimate[:, :, 1:] - true[:, :, 1:]
            errfit = error.mean(1)
            errtime = errfit.mean(0)
            rows.append(
                [
                    src,
                    k,
                    rmse(error),
                    rmse(errfit),
                    rmse(errtime),
                    np.mean(estimate[:, :, 15]),
                    np.mean(true[:, :, 15]),
                    per[0],
                    proxy[0],
                    100 * per[15] / per[0],
                    100 * proxy[15] / proxy[0],
                    rmse(100 * (per[1:] / per[0] - proxy[1:] / proxy[0])),
                ]
            )
            for i in range(16):
                cells.append(
                    [
                        src,
                        k,
                        i,
                        per[i],
                        proxy[i],
                        np.mean(estimate[:, :, i]),
                        np.mean(true[:, :, i]),
                    ]
                )
    table = pd.DataFrame(
        rows,
        columns=[
            "source",
            "method",
            "record_rmse",
            "fit_rmse",
            "curve_rmse",
            "estimated_difference",
            "difference",
            "R_early",
            "estimated_R_early",
            "retained_pct",
            "estimated_retained_pct",
            "fraction_rmse_pp",
        ],
    )
    table.to_csv(D / "influence.csv", index=False)
    pd.DataFrame(
        cells,
        columns=["source", "method", "extra", "R_shift", "proxy_shift", "estimate", "difference"],
    ).to_csv(D / "influence_curves.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
