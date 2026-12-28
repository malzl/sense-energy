"""Sensitivity of the existing two-duration menu to top-four approximations."""

import sys, os, subprocess
from pathlib import Path

C = Path(__file__).parent.resolve()
S = C.parent
sys.path.insert(0, str(S))
import numpy as np
import pandas as pd


def study(task):
    home = S / "local" / task / "test"
    ensemble = np.load(home / "daily.npy", mmap_mode="r")
    os.environ["SPANS_SLOTS"] = str(ensemble.shape[-1])
    import budget
    from temporal_selection import configure
    from temporal_test import comparisons

    configure()
    from coordinates import encode, decode

    y = np.load(home / "y.npy", mmap_mode="r")
    meta = pd.read_csv(home / "index.csv")
    truth = budget.reductions(y)
    z = {key: [[], []] for key in ["history", "coordinates", "zero_4", "floor_4"]}
    for off in range(0, len(y), 512):
        batch = ensemble[off : off + 512]
        t = batch.shape[-1]
        top = np.argsort(-batch, kind="stable", axis=-1)[..., :5]
        high = np.take_along_axis(batch, top, axis=-1)
        sparse = np.zeros_like(batch)
        np.put_along_axis(sparse, top[..., :4], high[..., :4], axis=-1)
        code, _ = encode(batch, t // 4, 0.20)
        data = {
            "history": batch,
            "coordinates": decode(code, t),
            "zero_4": sparse,
            "floor_4": np.maximum(0.0, sparse - high[..., 4:]),
        }
        for name, x in data.items():
            for i, v in enumerate(budget.reductions(x)):
                z[name][i].append(v)
    results = {}
    for name, lst in z.items():
        pred = [np.concatenate(v) for v in lst]
        metrics = budget.evaluate(pred, truth)
        results[name] = {k: metrics[k] for k in ["joint", "joint_0", "joint_5", "decline_5"]}
        results[name]["best_expected"] = np.maximum(pred[0].max(1), pred[1].max(1))
    for k in results["history"]:
        np.testing.assert_allclose(
            results["history"][k], results["coordinates"][k], rtol=0.0, atol=1.0e-8
        )
    d = comparisons(task, meta, results, 14)
    prior = (
        pd.read_csv(S / "review_rerun/tables/selected_overview.csv")
        .query("task==@task and method=='history'")
        .iloc[0]
    )
    for k in ["joint", "joint_0", "joint_5"]:
        np.testing.assert_allclose(
            d.query("method=='history' and metric==@k")["mean"].item(), prior[k], atol=1.0e-8
        )
    d.to_csv(C / "controls" / f"costs_{task}.csv", index=False)
    print(task, "completed", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        study(sys.argv[1])
    else:
        from summarise import TASKS

        for task in TASKS:
            subprocess.run([sys.executable, "-Bu", __file__, task], check=True)
        pd.concat([pd.read_csv(C / "controls" / f"costs_{t}.csv") for t in TASKS]).to_csv(
            C / "costs.csv", index=False
        )
