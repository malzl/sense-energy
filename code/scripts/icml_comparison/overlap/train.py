"""Matched random crops with two frozen initialisations and complementary site folds."""

import os

os.environ.update(
    HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1"
)
import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from sampling import BATCH, DOSES, GAP, OUT, SEEDS, SIZES, SOURCES, C, H, blocks, read, save


def network(size):
    from chronos.chronos_bolt import ChronosBoltModelForForecasting
    from exposure import DIGEST

    file = Path(
        os.environ.get(
            "BOLT_" + size.upper(), "/tmp/sense-icml27-bolt" + ("-mini" if size == "mini" else "")
        )
    )
    expected = (
        DIGEST
        if size == "tiny"
        else {
            "config.json": "4299e93f30bb8d99d8f7dbaa39a1dfc6bf827ae67d4ef4c0b6ba4ca3df514980",
            "model.safetensors": "1a1a4297f132b808c5c7da24e3cce549d519c01ff5c2661fcad404baba018f24",
        }
    )
    for name, value in expected.items():
        with (file / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == value
    net = ChronosBoltModelForForecasting.from_pretrained(str(file), local_files_only=True)
    total = sum(p.numel() for p in net.parameters())
    assert total == (8652672 if size == "tiny" else 21236096)
    print(size, total, flush=True)
    return net.to("cuda")


def tensors(d):
    x = torch.as_tensor(d["x"], device="cuda")
    s = torch.as_tensor(d["j"], device="cuda")
    starts = torch.as_tensor(d["origin"], device="cuda")
    ctx = x[s[:, None], starts[:, None] + torch.arange(-C, 0, device="cuda")]
    y = x[s[:, None], starts[:, None] + torch.arange(GAP, GAP + 48, device="cuda")]
    scale = torch.as_tensor(d["scale"][d["j"]], dtype=torch.float32, device="cuda")
    assert torch.isfinite(y).all()
    return x, ctx, y, scale


@torch.inference_mode()
def score(net, ctx, y, scale):
    net.eval()
    weights = torch.tensor([0.15] + [0.1] * 7 + [0.15], device="cuda")[None, :, None]
    coeff = 2 * weights.cumsum(1) - 1 - weights
    results = []
    for i in range(0, len(ctx), 512):
        sl = slice(i, i + 512)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(context=ctx[sl]).quantile_preds[:, :, GAP : GAP + 48]
        q = p.float().sort(1).values
        v = (((q - y[sl, None]).abs() - q * coeff) * weights).sum(1).mean(1)
        results.append(100 * v / scale[sl])
    out = torch.cat(results).cpu().numpy()
    assert np.isfinite(out).all() and (out >= -1e-4).all()
    return out


def train(net, d, data, f, period, seed):
    torch.manual_seed(seed + 6001)
    local = copy.deepcopy(net)
    opt = torch.optim.AdamW(local.parameters(), lr=1e-4, fused=True)
    scores = []
    x = data[0]
    shifts = torch.arange(-C, H, device="cuda")
    for epoch, (s, at) in enumerate(blocks(d, f, period, seed), 1):
        bank = x[
            torch.as_tensor(s, device="cuda")[:, None],
            torch.as_tensor(at, device="cuda")[:, None] + shifts,
        ]
        local.train()
        accum = torch.zeros((), device="cuda")
        for b in bank.split(BATCH):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = local(context=b[:, :C], target=b[:, C:]).loss
            accum += loss.detach()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
            opt.step()
        assert torch.isfinite(accum)
        if epoch in DOSES:
            scores.append(score(local, *data[1:]))
    return np.stack(scores)


def main():
    os.umask(0o077)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        min(0.25, 9e9 / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    models = {k: network(k) for k in SIZES}
    for seed in SEEDS:
        for source in SOURCES:
            d = read(source)
            data = tensors(d)
            for name, net in models.items():
                frozen = f"{source}_{name}_frozen"
                if not (OUT / (frozen + ".npz")).exists():
                    z = score(net, *data[1:])
                    save(frozen, score=z)
                    print(frozen, len(z), round(z.mean(), 4), flush=True)
                for f in (0, 1):
                    for period in (0, 1):
                        key = f"{source}_{name}_{seed}_{f}_{period}"
                        if (OUT / (key + ".npz")).exists():
                            continue
                        z = train(net, d, data, f, period, seed)
                        save(key, score=z)
                        print(
                            key,
                            round(time.monotonic() - t, 1),
                            round(torch.cuda.max_memory_reserved() / 1e9, 2),
                            np.round(z.mean(1), 4),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
