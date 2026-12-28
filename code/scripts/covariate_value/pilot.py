"""Fixed-origin experiments using AutoGluon's documented Chronos-2 settings.
We call the underlying Chronos library, not the AutoGluon estimator.
"""

import gc
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from data import OUT, dataset

END = int(os.environ.get("END_GPU_UTC", 0))


def clock():
    if time.time() > END - 10:
        raise SystemExit("end of GPU window")


def setup():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(0.19 if "c3" in Path(sys.argv[0]).name else 0.30, 0)
    torch.set_num_threads(3)
    print(
        "GPU0",
        torch.cuda.get_device_name(0),
        "free GiB",
        round(torch.cuda.mem_get_info()[0] / 2**30, 1),
        flush=True,
    )


def load2():
    from chronos import Chronos2Pipeline

    p = (
        Path.home()
        / ".cache/huggingface/hub/models--amazon--chronos-2/snapshots/29ec3766d36d6f73f0696f85560a422f50e8498c"
    )
    return Chronos2Pipeline.from_pretrained(str(p), device_map="cuda", dtype=torch.float32)


def fit2(pipe, d, recipe, channels, steps=None):
    import tempfile
    from unittest.mock import patch

    from chronos.chronos2.dataset import Chronos2Dataset
    from peft import PeftModel
    from transformers import TrainerCallback, set_seed

    seed = d["seed"] + 4721
    set_seed(seed)
    nx = d["n"]
    L = d["ctx"]
    H = d["X"].shape[-1] - L
    k = len(channels)
    ids = [0] + [int(i) for i in channels]
    training = torch.from_numpy(d["X"][:nx][:, ids, :].copy())
    blank = torch.full((k + 1, H), torch.nan)
    records = [
        dict(context=x, future_covariates=blank, n_targets=1, n_covariates=k, n_future_covariates=k)
        for x in training
    ]
    mode, lr, total = {
        "lora": ("lora", 1e-5, 1000),
        "full": ("full", 1e-4, 2000),
        "low": ("full", 1e-6, 1000),
    }[recipe]
    if steps:
        total = steps
    seq = []
    orig = Chronos2Dataset._build_batch

    def track(self, indices):
        seq.append(list(indices))
        batch = orig(self, indices)
        if len(seq) == 1:
            raw = training[indices].flatten(0, 1)
            torch.testing.assert_close(batch["context"], raw[:, :L])
            torch.testing.assert_close(batch["future_target"][:: k + 1], raw[:: k + 1, L:])
            assert torch.isnan(batch["future_covariates"][:: k + 1]).all()
            for u in range(1, k + 1):
                assert torch.isnan(batch["future_target"][u :: k + 1]).all()
                torch.testing.assert_close(
                    batch["future_covariates"][u :: k + 1], raw[u :: k + 1, L:]
                )
        return batch

    start = time.monotonic()

    class Count(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % 50 == 0:
                clock()
                if state.global_step in (50, 250, 500, 1000, 1500, 2000):
                    print(
                        "progress",
                        recipe,
                        channels,
                        state.global_step,
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )

        def on_train_end(self, args, state, control, **kwargs):
            self.seen = state.global_step

    cb = Count()
    with (
        tempfile.TemporaryDirectory() as work,
        patch.object(Chronos2Dataset, "_build_batch", track),
        patch.object(type(pipe), "save_pretrained", lambda *a, **kw: None),
    ):
        fitted = pipe.fit(
            inputs=records,
            prediction_length=H,
            min_past=L,
            context_length=2048,
            num_steps=total,
            batch_size=32,
            learning_rate=lr,
            finetune_mode=mode,
            seed=seed,
            callbacks=[cb],
            output_dir=Path(work),
            disable_tqdm=True,
            remove_printer_callback=True,
        )
    assert cb.seen == total and isinstance(fitted.model, PeftModel) == (mode == "lora")
    seq = np.asarray(seq[:total])
    assert seq.shape == (total, math.ceil(32 / (k + 1)))
    counts = np.bincount(seq.ravel(), minlength=nx)
    print(
        "trained",
        recipe,
        channels,
        round(time.monotonic() - start, 1),
        "s",
        counts.mean(),
        (counts > 0).mean(),
        flush=True,
    )
    return fitted.model, counts


LEVELS = np.array([0.01] + [i / 20 for i in range(1, 20)] + [0.99])
WEIGHTS = np.diff(np.r_[0, (LEVELS[1:] + LEVELS[:-1]) / 2, 1])


# Each input string contains indices for physically present channels. An empty string omits all.
def variants(ch):
    if ch == "12":
        return ["12", "1", "2", "", "13", "14", "15", "52", "17"]
    if ch == "1":
        return ["1", "", "4", "5", "2"]
    if ch == "2":
        return ["2", "", "3", "5", "7"]
    if not ch:
        return [""]
    return [ch] + [ch.replace(c, "") for c in ch]


@torch.no_grad()
def score(model, d, arms, bs=96):
    model.eval()
    ctx = d["ctx"]
    H = d["X"].shape[-1] - ctx
    y = d["X"][:, 0, ctx:]
    x = torch.from_numpy(d["X"]).to("cuda")
    levels = torch.tensor(LEVELS, device="cuda", dtype=torch.float32)
    weights = torch.tensor(WEIGHTS, device="cuda", dtype=torch.float32)
    quant = model.quantiles.detach().float().reshape(-1).to("cuda")
    qi = torch.argmin((levels[:, None] - quant).abs(), dim=1)
    assert torch.allclose(quant[qi], levels)
    scores = {}
    for channels in arms:
        clock()
        k = len(channels) + 1
        ids = [0] + list(map(int, channels))
        out = []
        for i in range(0, len(y), bs):
            if i % (bs * 60) == 0:
                clock()
            raw = x[i : i + bs, ids, :]
            v = raw.flatten(0, 1)
            g = torch.arange(len(raw), device="cuda").repeat_interleave(k)
            cov = v[:, ctx:].clone()
            cov[::k] = torch.nan
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(
                    context=v[:, :ctx],
                    group_ids=g,
                    num_output_patches=math.ceil(H / 16),
                    future_covariates=cov,
                ).quantile_preds
            e = raw[:, 0, None, ctx:] - p[::k, qi, :H].float()
            loss = 2 * (levels[:, None] * e + torch.clamp(-e, min=0))
            out.append((loss.mean(-1) * weights).sum(-1))
        vals = torch.cat(out).cpu().numpy() * 100 / d["scale"]
        assert np.isfinite(vals).all()
        scores["c" + channels] = vals
        print(
            "CRPS",
            channels,
            [round(float(vals[d["fold"] == f].mean()), 5) for f in range(3)],
            flush=True,
        )
    return scores


def save(dest, d, counts, scores, **kwargs):
    meta = {k: d[k] for k in ("site", "day", "group", "fold", "seed", "ctx")}
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **meta, **scores, counts=counts, **kwargs)
    tmp.replace(dest)


def run2(tasks):
    setup()
    pipe = load2()
    key = None
    for ds, seed, recipe, channels in tasks:
        clock()
        path = OUT / f"{ds}_{seed}_c2_{recipe}_{channels or 'none'}.npz"
        if path.exists():
            continue
        if key != (ds, seed):
            d = dataset(ds, int(seed))
            key = (ds, seed)
        print(
            time.strftime("%FT%TZ", time.gmtime()),
            path.name,
            "starting",
            np.bincount(d["fold"]),
            flush=True,
        )
        start = time.monotonic()
        if recipe == "zero":
            model = pipe.model
            counts = np.zeros(d["n"], int)
        else:
            model, counts = fit2(pipe, d, recipe, channels)
        scores = score(model, d, variants(channels))
        save(path, d, counts, scores)
        print(
            path.name,
            "seconds",
            round(time.monotonic() - start, 2),
            "GB",
            round(torch.cuda.max_memory_reserved() / 1e9, 2),
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    tasks = [s.split(":") for s in sys.argv[1:]]
    run2(tasks)
