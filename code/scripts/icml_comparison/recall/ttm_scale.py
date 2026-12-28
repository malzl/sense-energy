"""Balanced assignment of authentic 90-minute histories to direct and repeated views.

Offline CPU replication with the IBM Granite TinyTimeMixer R2 checkpoint.
Run with the packages and weights described in icml_2027/alternate.py.
Set PYTHONPATH=/tmp/sense-icml27-ttm/packages. Each private register uses
independent system randomness. A repeat run reuses the register on disk.
"""

import hashlib
import os
import secrets
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.path.append(str(Path(__file__).resolve().parents[2] / "icml_2027"))
import numpy as np
from alternate import model
from pairs import DEST, pair, torch

SEED = 342
EPOCHS = (0, 1, 4, 16, 32, 64)
BATCH = 64
COUNTS = {"sense": 890, "uci": 1200}


def register(source, n):
    path = DEST / f"ttm_register_{source}_{SEED}_scale.npz"
    if not path.exists():
        bits = np.unpackbits(np.frombuffer(secrets.token_bytes((n + 7) // 8), dtype="u1"))[:n]
        with path.open("xb") as file:
            np.savez(file, bit=bits)
    with np.load(path) as data:
        bit = data["bit"].astype(int)
    assert bit.shape == (n,) and set(bit) == {0, 1}
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    return bit


def views(raw):
    x = torch.as_tensor(raw, dtype=torch.float32).reshape(len(raw), 2, 133, 3).mean(-1)
    direct, truth = x[:, :, :112], x[:, :, 117:]
    repeated = direct.repeat_interleave(3, -1)
    assert torch.isfinite(x).all()
    assert truth.shape == (len(raw), 2, 16)
    padded = torch.empty(len(raw), 2, 2, 512)
    observed = torch.zeros_like(padded, dtype=torch.bool)
    for k, view in enumerate([direct, repeated]):
        offset = 512 - view.shape[-1]
        padded[:, :, k, :offset] = view.mean(-1, keepdim=True)
        padded[:, :, k, offset:] = view
        observed[:, :, k, offset:] = True
    assert (observed.sum(-1) == torch.tensor([112, 336])).all()
    scale = (direct.var(-1, correction=0) + 1e-5).sqrt()
    return padded, observed, truth, scale


def forecasts(net, x, mask):
    """First axis indexes pairs and second axis indexes forecast representations."""
    b = len(x)
    out = net(
        past_values=x.reshape(-1, 512, 1), past_observed_mask=mask.reshape(-1, 512, 1)
    ).prediction_outputs
    out = out.reshape(b, 2, 96)
    return torch.stack([out[:, 0, 5:21], out[:, 1, 15:63].reshape(b, 16, 3).mean(-1)], 1)


@torch.inference_mode()
def evaluate(net, data, norm):
    net.eval()
    x, mask, truth, _ = data
    a = x.flatten(0, 1)
    b = mask.flatten(0, 1)
    pred = torch.cat(
        [forecasts(net, aa, bb) for aa, bb in zip(a.split(128), b.split(128), strict=True)]
    )
    pred = pred.reshape(len(x), 2, 2, 16)
    mae = (pred.double() - truth[:, :, None].double()).abs().mean(-1)
    score = 100 * mae.numpy() / norm[:, None, None]
    assert np.isfinite(score).all()
    return score


def run(source, bit):
    start = time.monotonic()
    raw, norm, site, group, day = pair(source)
    n = len(bit)
    assert len(site) == n and (norm > 0).all()
    train = np.zeros(n, dtype=bool)
    train[np.random.default_rng([SEED, 40268]).permutation(n)[: round(0.8 * n)]] = True
    sub = torch.as_tensor(np.flatnonzero(train))
    register_bits = torch.as_tensor(bit)[sub]
    select = (sub[:, None], torch.stack([register_bits, 1 - register_bits], 1))
    inputs = views(raw)
    x, mask, truth, scale = inputs
    idx = (*select, torch.arange(2))
    design, obs, label, std = x[idx], mask[idx], truth[select], scale[select]
    assert torch.equal(design[:, 0, -112:], x[sub, register_bits, 0, -112:])
    assert torch.equal(design[:, 1, -336:], x[sub, 1 - register_bits, 1, -336:])
    assert design.shape == (len(sub), 2, 512) and label.shape == (len(sub), 2, 16)
    torch.manual_seed(SEED + 40100)
    net = model()
    assert all(p.device.type == "cpu" for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=1.0e-4, foreach=True)
    rng = np.random.default_rng([SEED, 4977])
    data = dict(bit=bit, train=train, tagged=train, site=site, group=group, day=day)
    fn = DEST / f"ttm_{source}_{SEED}_scale_random.npz"
    steps = 0
    for epoch in range(max(EPOCHS) + 1):
        if epoch:
            net.train()
            for batch in torch.as_tensor(rng.permutation(len(sub))).split(BATCH):
                opt.zero_grad(set_to_none=True)
                pred = forecasts(net, design[batch], obs[batch])
                mae = (pred - label[batch]).abs().mean(-1)
                objective = (mae / std[batch]).sum(1).mean()
                assert torch.isfinite(objective)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                steps += 1
        if epoch not in EPOCHS:
            continue
        scores = evaluate(net, inputs, norm)
        data[f"cr_{epoch}"] = data[f"ma_{epoch}"] = scores
        match = (scores[:, 0, 0] + scores[:, 1, 1]) / 2
        cross = (scores[:, 0, 1] + scores[:, 1, 0]) / 2
        delta = cross - match
        margin = (1 - 2 * bit) * delta
        summary = [
            (margin[train] > 0).sum(),
            train.sum(),
            (margin[~train] > 0).sum(),
            (~train).sum(),
            margin[train].mean(),
        ]
        print(
            source,
            epoch,
            steps,
            round(time.monotonic() - start, 1),
            np.round(summary, 5),
            flush=True,
        )
        tmp = fn.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez(file, **data)
        tmp.replace(fn)
    assert all(v["step"].item() == steps for v in opt.state.values())


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    registers = {s: register(s, n) for s, n in COUNTS.items()}
    for dataset in COUNTS:
        run(dataset, registers[dataset])
