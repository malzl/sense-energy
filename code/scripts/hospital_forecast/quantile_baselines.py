"""Weekly historical analogues and direct quantile LightGBM on issued weather and demand."""

import sys

import lightgbm as lgb
import numpy as np
from design import DATES, load, positions
from scipy.interpolate import interp1d
from spatial import LEVELS
from trees import feature_table
from windows import CAL, save_predictions


def run(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")]
    pos, _ = positions(test)
    prior = np.stack(
        [a["hist"][pos - 336 * w, test.j.to_numpy()[:, None]] for w in range(1, 13)], axis=-1
    )
    if np.min(pos) - 336 * 12 < 0:
        raise ValueError("Insufficient preceding weekly analogues")
    destination = out / "distributions"
    destination.mkdir(exist_ok=True)
    quant = np.moveaxis(np.quantile(prior, LEVELS, axis=-1), 0, -1)
    save_predictions(destination, "weekly_analog", quant)
    save_predictions(out, "weekly_analog", quant[:, :, 6])
    x, base, scale, y, valid = feature_table(k, a)
    x = x[base + CAL + ["temperature", "heating_degree", "cooling_degree", "temperature_mean"]]
    labels = np.repeat(k.split.to_numpy(), 50)
    ok = valid & np.isfinite(y)
    train = (labels == "train") & ok
    val = (labels == "validation") & ok
    use = labels == "test"
    trained_levels = [0.05, 0.10, 0.25, 0.5, 0.75, 0.9, 0.95]
    predictions = []
    for alpha in trained_levels:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=450,
            num_leaves=31,
            min_child_samples=80,
            learning_rate=0.05,
            random_state=413,
            n_jobs=6,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(
            x.loc[train],
            y[train] / scale[train],
            eval_set=[(x.loc[val], y[val] / scale[val])],
            eval_metric="quantile",
            callbacks=[lgb.early_stopping(32, verbose=False)],
        )
        predictions.append(model.predict(x.loc[use]) * scale[use])
        print(study, alpha, model.best_iteration_, flush=True)
    q = np.sort(np.stack(predictions, axis=-1), axis=-1)
    expanded = interp1d(trained_levels, q, axis=-1, assume_sorted=True)(LEVELS).reshape(
        -1, 50, len(LEVELS)
    )
    save_predictions(destination, "lgb_quantile", expanded)
    save_predictions(out, "lgb_quantile", expanded[:, :, 6])


if __name__ == "__main__":
    for study in sys.argv[1:] or DATES:
        run(study)
