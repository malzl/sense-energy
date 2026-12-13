"""Direct pooled LightGBM ablations, early stopping and held-out TreeSHAP."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from design import load, positions
from windows import CAL, EXTRA, save_predictions


def feature_table(k, a):
    t, valid = positions(k)
    j = k.j.to_numpy()[:, None]
    last = k["last"].to_numpy()[:, None]
    hist = a["hist"]
    recent = hist[last + np.arange(-335, 1), j]
    scale = np.maximum(recent.mean(axis=1, keepdims=True), 0.1)

    def broad(x):
        return np.broadcast_to(x, t.shape).ravel()

    f = {
        "lead_halfhours": (t - last - 1).ravel(),
        "last_reading": broad(hist[last, j] / scale),
        "mean_last_6h": broad(recent[:, -12:].mean(axis=1, keepdims=True) / scale),
        "mean_last_day": broad(recent[:, -48:].mean(axis=1, keepdims=True) / scale),
        "log_weekly_level": broad(np.log1p(scale)),
    }
    for days in [1, 2, 7, 14, 21, 28]:
        lag = t - 48 * days
        if days == 1:
            lag = np.where(lag > last, lag - 48, lag)
        f[f"lag_{days}d"] = (hist[lag, j] / scale).ravel()
    base = list(f)
    for n, c in enumerate(CAL):
        f[c] = a["calendar"][t, n].ravel()
    temp = a["weather"][t, j]
    f.update(
        temperature=temp.ravel(),
        heating_degree=np.maximum(15.5 - temp, 0).ravel(),
        cooling_degree=np.maximum(temp - 18, 0).ravel(),
        temperature_mean=broad((temp * valid).sum(axis=1, keepdims=True) / k.n.to_numpy()[:, None]),
    )
    for c in EXTRA:
        f[c] = broad(k[c].to_numpy()[:, None])
    return (
        pd.DataFrame(f, dtype="float32"),
        base,
        np.broadcast_to(scale, t.shape).ravel(),
        a["y"][t, j].ravel(),
        valid.ravel(),
    )


def run(study, only=None):
    out, k, a = load(study)
    x, base, scale, y, valid = feature_table(k, a)
    labels = np.repeat(k.split.to_numpy(), 50)
    ok = valid & np.isfinite(y)
    train = (labels == "train") & ok
    val = (labels == "validation") & ok
    test = labels == "test"
    features = {"load": base, "calendar": base + CAL}
    features["weather"] = features["calendar"] + [
        "temperature",
        "heating_degree",
        "cooling_degree",
        "temperature_mean",
    ]
    features["temp_only"] = base + [
        "temperature",
        "heating_degree",
        "cooling_degree",
        "temperature_mean",
    ]
    if study == "mobility":
        features["visits"] = features["weather"] + EXTRA[:2]
        features["traffic"] = features["visits"] + EXTRA[2:]
        features["weather_roads"] = features["weather"] + EXTRA[2:]
    logs = {}
    shap = []
    rng = np.random.default_rng(413)
    sample = rng.choice(
        np.flatnonzero(test & ok & np.repeat(k.scheduled.to_numpy(), 50)),
        size=min(6000, (test & ok).sum()),
        replace=False,
    )
    for stage, cols in features.items():
        if only and stage != only:
            continue
        name = "lgb_" + stage
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=1600,
            learning_rate=0.045,
            num_leaves=31,
            min_child_samples=80,
            n_jobs=6,
            random_state=413,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(
            x.loc[train, cols],
            y[train] / scale[train],
            eval_set=[(x.loc[val, cols], y[val] / scale[val])],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(32, verbose=False)],
        )
        p = model.predict(x.loc[test, cols]) * scale[test]
        save_predictions(out, name, p.reshape(-1, 50))
        logs[stage] = {
            "rounds": model.best_iteration_,
            "validation_normalized_mae": model.best_score_["valid_0"]["l1"],
            "train_rows": int(train.sum()),
            "validation_rows": int(val.sum()),
        }
        contrib = model.predict(x.loc[sample, cols], pred_contrib=True)
        np.testing.assert_allclose(
            contrib.sum(axis=1), model.predict(x.loc[sample, cols]), rtol=1e-5, atol=1e-5
        )
        for group, mask in [
            ("all", np.ones(len(sample), bool)),
            ("heatwave", k.heatwave.to_numpy()[sample // 50]),
            ("cold spell", k.cold_spell.to_numpy()[sample // 50]),
        ]:
            if mask.any():
                for c, z in zip(cols, contrib[mask, :-1].T, strict=True):
                    shap.append(
                        (
                            stage,
                            group,
                            c,
                            int(mask.sum()),
                            100 * np.mean(np.abs(z)),
                            100 * np.mean(z),
                        )
                    )
        print(study, name, logs[stage], flush=True)
    file = out / "tree_validation.json"
    if only and file.exists():
        logs = {**json.loads(file.read_text()), **logs}
    file.write_text(json.dumps(logs, indent=2))
    tab = pd.DataFrame(
        shap,
        columns=[
            "stage",
            "regime",
            "feature",
            "sample_rows",
            "mean_abs_pct_weekly_scale",
            "mean_signed_pct_weekly_scale",
        ],
    )
    if only and (out / "shap.csv").exists():
        existing = pd.read_csv(out / "shap.csv")
        tab = pd.concat([existing[existing.stage.ne(only)], tab], ignore_index=True)
    tab.to_csv(out / "shap.csv", index=False)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        for study in ["main", "mobility"]:
            run(study)
