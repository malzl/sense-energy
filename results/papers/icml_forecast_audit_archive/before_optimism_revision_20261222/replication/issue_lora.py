"""Fit Chronos-2 with the AutoGluon 1.6 low-rank settings on assigned issue times.

Run from replication/ with the pinned inputs, or expose modern.py on PYTHONPATH.
The library samples a training record with replacement. Each record has exactly
one admissible split. No held-out input, weight or score enters the fit.
"""

import argparse
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from chronos.chronos2 import Chronos2Model, Chronos2Pipeline
from chronos.chronos2.dataset import Chronos2Dataset
from peft import PeftModel
from transformers import TrainerCallback, set_seed

from modern import ROOT, SOURCES, evaluate, metadata, setup
from modern_summary import estimate


def records(raw, early):
    """Align the same 48 labels to leads 16--63 or 1--48. NaNs are unscored."""
    history, lead, y, _ = setup(raw, early)
    labels = np.full((*early.shape, 63), np.nan, dtype="f")
    labels[early, 15:] = y[early]
    labels[~early, :48] = y[~early]
    assert np.isfinite(labels).sum(-1).min() == 48
    assert np.isfinite(labels).sum(-1).max() == 48
    ix = lead[..., None] + np.arange(48)
    np.testing.assert_array_equal(np.take_along_axis(labels, ix, axis=-1), y)
    return np.concatenate([history, labels], axis=-1).reshape(-1, 414)


class Count(TrainerCallback):
    def on_train_end(self, args, state, control, **kwargs):
        self.steps = state.global_step


def fit(base, data, seed, steps=1000):
    """Track origins passively, including only batches actually used by training."""
    set_seed(seed + 40100)
    batches = []
    orig = Chronos2Dataset._build_batch

    def track(self, indices):
        batches.append(indices.copy())
        return orig(self, indices)

    cb = Count()
    with (
        tempfile.TemporaryDirectory() as work,
        patch.object(Chronos2Dataset, "_build_batch", track),
    ):
        pipe = base.fit(
            inputs=data[:, None, :],
            prediction_length=63,
            min_past=351,
            context_length=2048,
            num_steps=steps,
            batch_size=32,
            learning_rate=1e-5,
            finetune_mode="lora",
            callbacks=[cb],
            seed=seed + 40100,
            output_dir=Path(work),
            disable_tqdm=True,
            remove_printer_callback=True,
        )
    assert isinstance(pipe.model, PeftModel)
    assert cb.steps == steps
    trainable, total = pipe.model.get_nb_trainable_parameters()
    assert 0 < trainable < total / 10
    assert all(("lora_" in k) == v.requires_grad for k, v in pipe.model.named_parameters())
    assert all(torch.isfinite(v).all() for v in pipe.model.parameters() if v.requires_grad)
    assert any(
        v.detach().abs().max() > 0 for k, v in pipe.model.named_parameters() if "lora_B" in k
    )
    seq = np.asarray(batches[:steps], dtype=int)
    assert seq.shape == (steps, 32)
    return pipe.model, np.bincount(seq.ravel(), minlength=len(data)), trainable


def summarise(src, p, initial):
    rows = []
    for seed in range(840, 845):
        with np.load(p / f"{src}_{seed}.npz") as f:
            d = dict(f)
        if rows:
            for k in ("day", "group", "site"):
                np.testing.assert_array_equal(d[k], rows[0][k])
        rows.append(d)
    m = np.stack([r["train"] for r in rows])
    assert np.all(m.sum(axis=0) == 4)
    cr = np.stack([r["cr"] for r in rows])
    r = (cr * m[..., None, None]).sum(0) / 4
    h = (cr * (~m[..., None, None])).sum(0)
    ans = estimate(rows[0], initial, r, h, 70, 1000, src, "chronos2_lora", 5)
    counts = np.concatenate([a["counts"] for a in rows])
    ans.update(
        steps=ans.pop("epoch"),
        trainable=int(d["trainable"]),
        min_draws=int(counts.min()),
        max_draws=int(counts.max()),
        n_presented=int(counts.sum()),
        n_unique=int((counts > 0).sum()),
        n_eligible=len(counts),
        actual_early=sum(int(a["nearly"]) for a in rows) / counts.sum(),
    )
    print(src, ans, flush=True)
    pd.DataFrame([ans]).to_csv(p / f"{src}_summary.csv", index=False)


def run(src, base, p):
    initial = None
    for seed in range(840, 845):
        t = time.monotonic()
        raw, norm, early, d = metadata(src, seed, 70)
        raw = raw.astype("f")
        if initial is None:
            initial = evaluate(base.model, raw, norm, "cuda")
        f = p / f"{src}_{seed}.npz"
        m = d["train"]
        if not f.exists():
            train = records(raw[m], early[m])
            model, counts, k = fit(base, train, seed)
            cr = evaluate(model, raw, norm, "cuda")
            assert np.isfinite(cr).all() and not np.array_equal(initial, cr)
            nearly = counts[early[m].ravel()].sum()
            assert counts.sum() == 32000
            tmp = f.with_suffix(".partial.npz")
            np.savez(tmp, **d, cr=cr, counts=counts, trainable=k, nearly=nearly)
            tmp.replace(f)
            print(
                src,
                seed,
                k,
                counts.min(),
                nearly,
                round(time.monotonic() - t, 1),
                "seconds",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()
        with np.load(f) as saved:
            for key, arr in d.items():
                np.testing.assert_array_equal(arr, saved[key])
    summarise(src, p, initial)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=["uci"], choices=SOURCES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True, mode=0o700)
    torch.set_num_threads(2)
    if not args.smoke:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
        torch.cuda.set_per_process_memory_fraction(
            7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
        )
    device = "cpu" if args.smoke else "cuda"
    base = Chronos2Pipeline(
        model=Chronos2Model.from_pretrained(str(ROOT), local_files_only=True).to(device)
    )
    np.testing.assert_allclose(base.model.quantiles.cpu().numpy()[2:20:2], np.arange(1, 10) / 10)
    if args.smoke:
        x = np.random.default_rng(42).normal(size=(16, 2, 399)).astype("f")
        a = np.tile([True, False], (16, 1))
        t = records(x, a)
        ds = Chronos2Dataset(
            t[:, None, :],
            context_length=2048,
            prediction_length=63,
            batch_size=32,
            min_past=351,
            output_patch_size=16,
            mode="train",
        )
        b = ds._build_batch(list(range(32)))
        np.testing.assert_array_equal(b["context"].numpy(), t[:, :351])
        np.testing.assert_array_equal(b["future_target"].numpy(), t[:, 351:])
        model, n, k = fit(base, t, 840, steps=1)
        print("Smoke test", n.sum(), k)
    else:
        for src in args.sources:
            run(src, base, args.out)


if __name__ == "__main__":
    main()
