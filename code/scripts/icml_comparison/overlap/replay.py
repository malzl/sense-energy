"""Equivalent CUDA graph implementation. Verify bitwise checkpoint equality first."""

import copy
import os
import time

import numpy as np
from sampling import BATCH, DOSES, OUT, SEEDS, SIZES, SOURCES, C, H, blocks, read, save
from train import network, score, tensors, torch


def replay(net, d, data, f, period, seed, *, return_fitted=False):
    torch.manual_seed(seed + 6001)
    local = copy.deepcopy(net)
    opt = torch.optim.AdamW(local.parameters(), lr=1e-4, fused=True, capturable=True)
    scores = []
    x = data[0]
    shifts = torch.arange(-C, H, device="cuda")
    buf = torch.empty((BATCH, C + H), device="cuda")
    accum = torch.zeros((), device="cuda")
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = local(context=buf[:, :C], target=buf[:, C:]).loss
        accum.add_(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(local.parameters(), 1.0)
        opt.step()

    count = 0
    for epoch, (s, at) in enumerate(blocks(d, f, period, seed), 1):
        bank = x[
            torch.as_tensor(s, device="cuda")[:, None],
            torch.as_tensor(at, device="cuda")[:, None] + shifts,
        ]
        local.train()
        for b in bank.split(BATCH):
            buf.copy_(b)
            if count < 4:
                step()
            else:
                if count == 4:
                    with torch.cuda.graph(graph):
                        step()
                graph.replay()
            count += 1
        assert torch.isfinite(accum)
        if epoch in DOSES:
            scores.append(score(local, *data[1:]))
    assert all(v["step"].item() == count for v in opt.state.values())
    if return_fitted:
        return np.stack(scores), local
    return np.stack(scores)


def main():
    os.umask(0o077)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        min(0.115, 4.5e9 / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    models = {k: network(k) for k in SIZES}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for size in SIZES:
            key = f"sense_{size}_103_0_0"
            while not (OUT / (key + ".npz")).exists():
                time.sleep(2)
            d = read("sense")
            data = tensors(d)
            z = replay(models[size], d, data, 0, 0, 103)
            ref = read(key)["score"]
            print(
                size,
                round(time.monotonic() - t, 1),
                round(torch.cuda.max_memory_reserved() / 1e9, 2),
                np.max(abs(z - ref)),
                np.mean(abs(z - ref)),
                flush=True,
            )
            np.testing.assert_array_equal(z, ref)
        for seed in SEEDS[::-1]:
            for source in SOURCES[::-1]:
                d = read(source)
                data = tensors(d)
                for name in SIZES[::-1]:
                    net = models[name]
                    for f in (1, 0):
                        for period in (1, 0):
                            key = f"{source}_{name}_{seed}_{f}_{period}"
                            if (OUT / (key + ".npz")).exists():
                                continue
                            z = replay(net, d, data, f, period, seed)
                            if (OUT / (key + ".npz")).exists():
                                np.testing.assert_array_equal(z, read(key)["score"])
                            else:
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
