"""Frozen inference. Save only scaled losses locally for paired inference."""

import argparse
import gc
import os
import time
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
)
import numpy as np
import torch
from common import CONFIGS, DECILES, ORIGINS, cases, context, crps, repaired, save

HUB = Path.home() / ".cache/huggingface/hub"


def make_model(name):
    if name.startswith("bolt"):
        if name == "bolt-tiny":
            from exposure import network

            model = network(1).eval()
        else:
            from chronos.chronos_bolt import ChronosBoltModelForForecasting

            model = ChronosBoltModelForForecasting.from_pretrained(
                "/tmp/sense-icml27-bolt-mini", local_files_only=True
            ).eval()

        def bolt(x, h):
            x = np.pad(x, ((0, 0), (351 - x.shape[1], 0)), constant_values=np.nan)
            return (
                model(context=torch.from_numpy(x)).quantile_preds[:, :, :h].transpose(1, 2).numpy()
            )

        return bolt
    if name == "timesfm-3":
        import timesfm3

        path = (
            HUB
            / "models--google--timesfm-3.0-pytorch/snapshots/297aa8f81ab7e152fa70c00de64e2da596d50572"
        )
        model = timesfm3.TimesFM3Forecaster.from_pretrained(
            str(path), device="cuda", local_files_only=True
        )
        np.testing.assert_allclose(model.config.quantiles, DECILES)

        def timesfm3run(x, h):
            return np.stack(
                [
                    r.quantiles
                    for r in model.predict_batch(
                        contexts=list(repaired(x)), horizon=h, return_quantiles=True
                    )
                ]
            )

        return timesfm3run
    if name == "timesfm-2.5":
        import timesfm

        path = (
            HUB
            / "models--google--timesfm-2.5-200m-pytorch/snapshots/1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
        )
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            str(path), torch_compile=False, local_files_only=True
        )
        model.compile(
            timesfm.ForecastConfig(
                max_context=384,
                max_horizon=64,
                per_core_batch_size=16,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                fix_quantile_crossing=True,
            )
        )

        def timesfmrun(x, h):
            _, v = model.forecast(horizon=h, inputs=list(repaired(x)))
            return v[:, :, 1:]

        return timesfmrun
    from forecast import load, runbatch

    key = {
        "chronos3-base": "base",
        "chronos2": "chronos2",
        "timestral-209m": "timestral",
        "chronos3-large": "base",
    }[name]
    if name == "chronos3-large":
        from chronos import Chronos3Pipeline

        path = (
            HUB
            / "models--amazon--chronos-3-large/snapshots/7145d9f8c5e26d06b13dd03a26cb3276e22be9f6"
        )
        pipe = Chronos3Pipeline.from_pretrained(str(path), device_map="cuda", dtype=torch.bfloat16)
        model, lev = pipe.model.eval(), np.asarray(pipe.quantiles)
    else:
        model, lev = load(key)
    idx = [np.abs(lev - v).argmin() for v in DECILES]
    np.testing.assert_allclose(lev[idx], DECILES)

    def predict(x, h):
        if key == "timestral":
            x = repaired(x)
        pred, _ = runbatch(model, key, torch.from_numpy(x).cuda(), h, 0, lev)
        return pred[:, :, idx].cpu().numpy()

    return predict


@torch.inference_mode()
def run(names):
    use_gpu = any(not n.startswith("bolt") for n in names)
    torch.set_num_threads(1)
    if use_gpu:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
        limit = 6.2 * 1024**3
        torch.cuda.set_per_process_memory_fraction(
            limit / torch.cuda.get_device_properties(0).total_memory
        )
    data = {s: cases(s) for s in CONFIGS}
    for name in names:
        t = time.monotonic()
        predict = make_model(name)
        vals = {}
        for src, d in data.items():
            cols = []
            for key in ORIGINS:
                x, gap = context(d, key)
                batch = 64 if name.startswith("bolt") else 16
                q = np.concatenate(
                    [predict(x[i : i + batch], 48 + gap)[:, gap:] for i in range(0, len(x), batch)]
                )
                cols.append(crps(q, d))
            vals[src] = np.column_stack(cols)
        save(name, vals)
        print(name, round(time.monotonic() - t, 1), "seconds", flush=True)
        del predict
        gc.collect()
        if use_gpu:
            print("Peak reserved MiB", torch.cuda.max_memory_reserved() / 2**20, flush=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    run(p.parse_args().models)
