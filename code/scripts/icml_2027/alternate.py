r"""Controlled label exposure with IBM Granite TinyTimeMixer R2 on development data.

https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2/tree/d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f
Place config.json and model.safetensors from this revision under TTM_ROOT.
The pilot used granite-tsfm==0.3.12, torch==2.5.1 and transformers==5.16.1.
To reproduce the run, install the extra package separately.

    .venv/bin/python -m pip install --no-deps --only-binary=:all: \
        --target /tmp/sense-icml27-ttm/packages granite-tsfm==0.3.12
    CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 \
        PYTHONPATH=/tmp/sense-icml27-ttm/packages \
        .venv/bin/python code/scripts/icml_2027/alternate.py

This script runs offline on CPU and saves only aggregate metrics. Nested inputs
are aligned at the right of the 512 positions, with missing and padding slots
masked and filled at the observed mean (zero after internal standardization).
The optimization loss divides the absolute label error by the observed context
standard deviation with the TTM variance floor. Evaluation divides MAE by the
fixed pre-period series mean, as in origins.py. Interaction is the late minus
early change in that score under exact exposure minus the same change under
prior exposure. A positive interaction indicates that the exact-label advantage
is greater at the earlier forecast origin.
"""

from __future__ import annotations

import copy
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from exposure import OUT, SHIFTS, assign, boot, samples
from origins import ARMS
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score

MODEL = Path(os.environ.get("TTM_ROOT", "/tmp/sense-icml27-ttm/model"))
REVISION = "d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f"
HASHES = {
    "config.json": "5e2367547c103e92cb8ebc63cbd5ad4d7bf83facad5a2a2ec261fa770ed659d5",
    "model.safetensors": "a706726a7eb01bbcb42994b7dcb3c06ea9557898dbae8d480eb04fe8ccb89710",
}
DOSES = [1, 4, 16]
SEED = 103
LR = 1e-4


def model():
    from tsfm_public import TinyTimeMixerConfig, TinyTimeMixerForPrediction

    for name, digest in HASHES.items():
        with (MODEL / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    cfg = TinyTimeMixerConfig.from_json_file(str(MODEL / "config.json"))
    assert cfg.context_length == 512 and cfg.prediction_length == 96
    net = TinyTimeMixerForPrediction(cfg).cpu()
    net.load_state_dict(load_file(MODEL / "model.safetensors", device="cpu"), strict=True)
    assert sum(p.numel() for p in net.parameters()) == 805280
    return net


def inputs(bank):
    rows = []
    for offset in [0, 15]:
        for label in ["prior", "exact"]:
            case = bank[:, list(SHIFTS).index(label)]
            x = torch.full((len(bank), 512), torch.nan)
            x[:, 176 - offset :] = case[:, : 336 + offset]
            mask = x.isfinite()
            x = torch.where(mask, x, x.nanmean(1, keepdim=True))
            mean = (x * mask).sum(1) / mask.sum(1)
            scale = ((((x - mean[:, None]) * mask) ** 2).sum(1) / mask.sum(1) + 1e-5).sqrt()
            start = torch.full_like(scale, 15 - offset)
            rows.append(
                torch.cat([x, mask.float(), scale[:, None], start[:, None], case[:, -48:]], 1)
            )
    data = torch.stack(rows, 1)
    assert data.isfinite().all() and torch.equal(data[:, 1, -48:], data[:, 3, -48:])
    assert SHIFTS["prior"] == -399 and SHIFTS["exact"] == 0
    return data


def absolute(net, batch):
    out = net(past_values=batch[:, :512, None], past_observed_mask=batch[:, 512:1024, None].bool())
    positions = batch[:, 1025, None].long() + torch.arange(48)
    pred = out.prediction_outputs[..., 0].gather(1, positions)
    return (pred - batch[:, -48:]).abs().mean(1)


@torch.inference_mode()
def score(net, data, scale):
    net.eval()
    errors = torch.cat([absolute(net, b) for b in data[:, [1, 3]].flatten(0, 1).split(64)])
    assert errors.isfinite().all()
    return errors.numpy().reshape(-1, 2).astype(float) / scale[:, None]


def train(net, data, scale):
    before = score(net, data, scale)
    results = np.empty((len(DOSES), len(data), 4, 2))
    t0 = time.monotonic()
    for r, rotation in enumerate(assign(len(data), 4, SEED)):
        torch.manual_seed(SEED)
        local = copy.deepcopy(net)
        opt = torch.optim.AdamW(local.parameters(), lr=LR, foreach=True)
        a = data[torch.arange(len(data)), torch.tensor(rotation)]
        for ep in range(1, max(DOSES) + 1):
            local.train()
            for b in a[torch.randperm(len(a))].split(32):
                opt.zero_grad(set_to_none=True)
                loss = (absolute(local, b) / b[:, 1024]).mean()
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
                opt.step()
            if ep in DOSES:
                results[DOSES.index(ep), np.arange(len(data)), rotation] = score(local, data, scale)
        print("TTM rotation", r + 1, "seconds", round(time.monotonic() - t0), flush=True)
        del local, opt
    return before, results


def summarize(day, j, g, base, z):
    a = np.concatenate([z, base[:, None]], axis=1)
    site, b = boot(a.reshape(len(day), -1), day, j, g, draws=2000, block=28)
    site = site.reshape(-1, 5, 2)
    b = b.reshape(-1, 5, 2)
    names = ARMS + ["frozen"]
    mean = site.mean(0)
    rows = []
    for i, name in enumerate(names):
        for h, o in enumerate([0, 15]):
            for ref, origin in [(i, 0), (0, h), (2, h), (4, h)]:
                if i == ref and h == origin:
                    continue
                lo, hi = np.percentile(100 * (1 - b[:, i, h] / b[:, ref, origin]), [2.5, 97.5])
                rows.append(
                    dict(
                        arm=name,
                        origin=o,
                        metric="mae",
                        ref=names[ref],
                        ref_origin=15 * origin,
                        avg=mean[i, h],
                        baseline=mean[ref, origin],
                        gain=100 * (1 - mean[i, h] / mean[ref, origin]),
                        low=lo,
                        high=hi,
                        wins=(site[:, i, h] < site[:, ref, origin]).sum(),
                    )
                )
    for i in [0, 2]:

        def interaction(v, k=i):
            return (v[:, k, 0] - v[:, k + 1, 0]) - (v[:, k, 1] - v[:, k + 1, 1])

        diff = interaction(site)
        lo, hi = np.percentile(interaction(b), [2.5, 97.5])
        rows.append(
            dict(
                arm=names[i + 1],
                origin=0,
                metric="interaction",
                ref=names[i],
                ref_origin=15,
                avg=diff.mean(),
                baseline=0.0,
                gain=np.nan,
                low=lo,
                high=hi,
                wins=(diff > 0).sum(),
            )
        )
    return pd.DataFrame(rows)


def audits(before, results):
    log = np.log(results.clip(min=1e-8))
    frozen = np.log(before.clip(min=1e-8))
    truth = np.broadcast_to([0, 1], (len(results), 2))
    rows = []
    for label, i, h in [("early", 0, 0), ("late", 2, 1)]:
        pair = log[:, i : i + 2]
        change = pair[:, :, 1 - h] - pair[:, :, h]
        base = frozen[:, 1 - h] - frozen[:, h]
        for method, value in [
            ("negative_loss", -pair[:, :, h]),
            ("relative_loss", frozen[:, h, None] - pair[:, :, h]),
            ("revision", change),
            ("net_revision", change - base[:, None]),
        ]:
            assert value.shape == truth.shape
            rows.append(
                dict(target=label, method=method, auc=roc_auc_score(truth.ravel(), value.ravel()))
            )
    return pd.DataFrame(rows)


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    net = model()
    OUT.mkdir(exist_ok=True, parents=True)
    for source in ["sense", "uci"]:
        day, j, g, x, scale = samples(source)
        before, results = train(net, inputs(x), scale)
        meta = dict(
            source=source,
            seed=SEED,
            lr=LR,
            cases=len(day),
            sites=len(set(j)),
            groups=len(set(g)),
            dates=len(set(day)),
            revision=REVISION,
            steps_per_epoch=(len(day) + 31) // 32,
        )
        frames = []
        checks = []
        for dose, z in zip(DOSES, results, strict=True):
            frames.append(summarize(day, j, g, before, z).assign(dose=dose, **meta))
            checks.append(audits(before, z).assign(dose=dose, **meta))
        report = pd.concat(frames)
        report.to_csv(OUT / f"alternate_{source}.csv", index=False)
        pd.concat(checks).to_csv(OUT / f"alternate_audit_{source}.csv", index=False)
        print(
            report[(report.origin == 15) & (report.arm == report.ref) & (report.dose == 16)][
                ["arm", "avg", "baseline", "gain", "low", "high", "wins"]
            ]
            .round(5)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    run()
