"""Refit Bolt on identical training periods in half-hour and 90-minute units."""

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
from replay import network, replay, tensors, torch
from sampling import BATCH, OUT, SEEDS, SOURCES, C, blocks, read

sys.path.append(str(Path(__file__).resolve().parents[1]))
from coupling import measures

DEST = OUT.parent / "coupling"


def matched(net, d, values, fold, seed, factor):
    torch.manual_seed(seed + 6001)
    model = copy.deepcopy(net)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True, capturable=True)
    offsets = torch.arange(-C, 63, device="cuda")
    buf = torch.empty((BATCH, (C + 63) // factor), device="cuda")
    summed = torch.zeros((), device="cuda")
    g = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            labels = torch.nn.functional.pad(
                buf[:, C // factor :], (0, 64 - 63 // factor), value=float("nan")
            )
            loss = model(context=buf[:, : C // factor], target=labels).loss * factor
        summed.add_(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    count = 0
    for series, origins in blocks(d, fold, 0, seed):
        a = values[
            torch.as_tensor(series, device="cuda")[:, None],
            torch.as_tensor(origins, device="cuda")[:, None] + offsets,
        ]
        if factor == 3:
            a = a.reshape(len(a), 133, 3).mean(-1)
        assert a.shape[1] == buf.shape[1] and torch.isfinite(a[:, C // factor :]).all()
        for b in a.split(BATCH):
            buf.copy_(b)
            if count < 4:
                step()
            else:
                if count == 4:
                    with torch.cuda.graph(g):
                        step()
                g.replay()
            count += 1
        assert torch.isfinite(summed)
    assert all(v["step"].item() == count for v in opt.state.values())
    return model


@torch.inference_mode()
def scores(model, test):
    context, target, scale = test
    model.eval()
    coarse = context.reshape(len(context), 112, 3).mean(-1)
    y = target.reshape(len(context), 16, 3).mean(-1).cpu().numpy()
    rows = []
    for a, f in [(coarse, 1), (coarse.repeat_interleave(3, dim=1), 3), (context, 3)]:
        quantiles = []
        for x in a.split(512):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = model(context=x).quantile_preds[:, :, 5 * f : 21 * f]
            quantiles.append(q.float().transpose(1, 2).reshape(len(x), 16, f, 9).cpu().numpy())
        q = np.concatenate(quantiles)
        v = measures(q, y)
        if f == 1:
            v[:, :, 0] = v[:, :, 1]
            v[:, :, 2] = v[:, :, 1]
        point = np.abs(np.sort(q, axis=-1)[:, :, :, 4].mean(-1) - y)
        rows.append(
            np.concatenate([v, point[..., None]], axis=-1).mean(1)
            * 100
            / scale.cpu().numpy()[:, None]
        )
    result = np.stack(rows)
    assert np.isfinite(result).all()
    return result


def main():
    os.umask(0o077)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        min(0.115, 4.5e9 / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    net = network("tiny")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for source in SOURCES:
            d = read(source)
            data = tensors(d)
            selected = torch.isfinite(data[1]).all(1)
            ids = selected.cpu().numpy().nonzero()[0]
            series = d["j"][ids]
            for seed in SEEDS:
                for fold in [0, 1]:
                    key = f"{source}_tiny_{seed}_{fold}_0"
                    indices = np.flatnonzero(d["fold"][series] != fold)
                    case = ids[indices]
                    test = tuple(a[selected] for a in data[1:])
                    for scheme in ("coarse", "original", "fine"):
                        path = DEST / f"{key}_{scheme}.npz"
                        if path.exists():
                            continue
                        if scheme == "original":
                            prior, m = replay(net, d, data, fold, 0, seed, return_fitted=True)
                            np.testing.assert_array_equal(prior, read(key)["score"])
                        else:
                            m = matched(net, d, data[0], fold, seed, 3 if scheme == "coarse" else 1)
                        loss = scores(m, test)[:, indices]
                        if scheme == "original":
                            base = read("units_" + key)
                            np.testing.assert_array_equal(base["ids"][indices], case)
                            ref = base["values"][:, 0, indices]
                            print(
                                "difference by batches",
                                np.abs(ref - loss[:, :, 1]).mean(),
                                np.abs(ref - loss[:, :, 1]).max(),
                                flush=True,
                            )
                        print(
                            key,
                            scheme,
                            round(time.monotonic() - t, 1),
                            len(case),
                            np.round(loss.mean(1)[:, :3], 3),
                            flush=True,
                        )
                        temp = path.with_suffix(".partial.npz")
                        np.savez(temp, ids=case, loss=loss)
                        temp.replace(path)
                        del m


if __name__ == "__main__":
    main()
