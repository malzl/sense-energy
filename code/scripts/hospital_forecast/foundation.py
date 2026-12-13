"""Run frozen local checkpoints on exactly the same clinical-site test issues."""

import argparse
import importlib.util
import os
import sys

import numpy as np
import torch
from windows import LENGTH, ROOT, STAGES, load_inputs, save_predictions, windows

# Both checkpoint environments share CPython with the project but omit its Parquet reader.
if importlib.util.find_spec("pyarrow") is None:
    sys.path.append(
        str(
            ROOT
            / ".venv/lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
    )
sys.path.insert(0, str(ROOT / "code/scripts/temperature_policy"))
from tsfm_batch_worker import load_model, run_batches

LEVELS = [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]


def run(family, only=None, cohort=None, distribution=False, copula_history=False):
    if copula_history:
        from copula_dates import historical_issues

        only, distribution = ["load"], True
    levels = LEVELS if distribution else [0.5]
    if not torch.cuda.is_available():
        raise RuntimeError("The foundation replay requires a visible GPU.")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if family == "chronos2":
        from chronos import BaseChronosPipeline

        from sense_energy.compute import configure_torch
        from sense_energy.experiments.zero_shot import _to_array

        configure_torch()
        model = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-2",
            revision="29ec3766d36d6f73f0696f85560a422f50e8498c",
            device_map="cuda:0",
            torch_dtype=torch.bfloat16,
        )
    else:
        model = load_model(family, "cuda:0")
    for study, stages in STAGES.items():
        if cohort and study != cohort:
            continue
        out, k, a = load_inputs(study)
        k = historical_issues(k) if copula_history else k[k.split.eq("test")]
        horizon = int((k["first"] + k.n - 1 - k["last"]).max())
        for stage in stages:
            if only and stage not in only:
                continue
            name = f"{family}_{stage}"
            result = []
            for i in range(0, len(k), 256):
                batch = k.iloc[i : i + 256]
                x, ext = windows(batch, a, stage, horizon)
                if family == "chronos2":
                    data = (
                        [
                            {
                                "target": x[n],
                                "past_covariates": {c: m[n, :LENGTH] for c, m in ext.items()},
                                "future_covariates": {c: m[n, LENGTH:] for c, m in ext.items()},
                            }
                            for n in range(len(x))
                        ]
                        if ext
                        else torch.from_numpy(x[:, None, :])
                    )
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        q, _ = model.predict_quantiles(
                            data,
                            prediction_length=horizon,
                            quantile_levels=levels,
                            batch_size=128,
                            cross_learning=False,
                        )
                    q = _to_array(q, torch)
                else:
                    cov = np.stack(list(ext.values()), axis=1) if ext else None
                    q, _ = run_batches(family, model, x, horizon, cov, levels, 32, "cuda:0")
                steps = (batch["first"] - batch["last"] - 1).to_numpy()[:, None] + np.minimum(
                    np.arange(50), batch.n.to_numpy()[:, None] - 1
                )
                result.append(np.take_along_axis(q, steps[:, :, None], axis=1))
            grid = np.concatenate(result)
            if distribution:
                destination = out / ("copula_history" if copula_history else "distributions")
                destination.mkdir(exist_ok=True)
                save_predictions(destination, name, np.sort(grid, axis=-1))
            else:
                save_predictions(out, name, grid[:, :, 0])
            print("Finished", study, name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["chronos2", "t0gamma", "timestral"])
    ap.add_argument("--stage", nargs="+")
    ap.add_argument("--study", choices=list(STAGES))
    ap.add_argument("--distribution", action="store_true")
    ap.add_argument(
        "--copula-history",
        action="store_true",
        help="Archive frozen load quantiles before the test period.",
    )
    args = ap.parse_args()
    run(args.family, args.stage, args.study, args.distribution, args.copula_history)
