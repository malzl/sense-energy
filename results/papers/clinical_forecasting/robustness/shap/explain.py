"""Reproduce the v2 static one-day LightGBM median, then explain it using TreeSHAP.

Run from repository root with .venv/bin/python -B results/papers/clinical_forecasting/robustness/shap/explain.py
Reads archived v2 inputs. Writes only aggregate results adjacent to this script.
"""

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

MODEL = "lgb_long_temp"


def main():
    # Load the numerical libraries after the CPU and thread settings above.
    import lightgbm as lgb
    import numpy as np
    import trees
    from common import OUT, load_cases, load_panel

    log = json.loads((OUT / "trees_d01.json").read_text())
    setup, original = log["setup"], log[MODEL]
    record = original["quantiles"]["0.5"]
    names = original["features"]
    params = setup["params"]
    assert names == trees.WITH_TEMP and original["temperature_source"] == "issued"
    assert params == {**trees.PARAMS, "num_threads": params["num_threads"]}
    assert setup["max_trees"] == trees.MAX_TREES and setup["patience"] == trees.PATIENCE
    a, roster = load_panel()
    cases = load_cases(1)
    keep = (cases.eligible & cases.split.isin(["train", "validation", "test"])).to_numpy()
    c = cases[keep].reset_index(drop=True)
    X, L, y = trees.Features(a, 1).build(c)
    T = trees.temperature_features(cases, np.flatnonzero(keep), c, "issued", 1)
    X = np.concatenate([X, T], axis=1)
    del T
    rows = {}
    for split in ("train", "validation"):
        mask = (c.split.eq(split) & c.usable).to_numpy()
        rows[split] = np.repeat(mask, 48) & np.isfinite(y)
        assert mask.sum() == original[split + "_cases"]
        assert rows[split].sum() == original[split + "_rows"]
    te = c.split.eq("test").to_numpy()
    test = c[te].reset_index(drop=True)
    assert test.j.nunique() == 77 and len(test) * 48 == original["test_rows"]
    tr, va = rows["train"], rows["validation"]
    cols = list(range(len(names)))
    dtr = lgb.Dataset(X[tr][:, cols], label=y[tr], feature_name=names, free_raw_data=True)
    dva = lgb.Dataset(X[va][:, cols], label=y[va], reference=dtr, free_raw_data=True)
    Xte = X[np.repeat(te, 48)][:, cols]
    del X, y
    print(
        "v2 median model. Train, validation, test slots", tr.sum(), va.sum(), len(Xte), flush=True
    )
    model = lgb.train(
        {**params, "alpha": 0.5},
        dtr,
        num_boost_round=trees.MAX_TREES,
        valid_sets=[dva],
        valid_names=["validation"],
        callbacks=[lgb.log_evaluation(250), lgb.early_stopping(trees.PATIENCE, verbose=True)],
    )
    print("Best iteration, validation loss", model.best_iteration, model.best_score, flush=True)
    from summaries import explain_and_check

    explain_and_check(
        model, Xte, L[te], test, a, roster, record, params["num_threads"], names, HERE
    )


if __name__ == "__main__":
    main()
