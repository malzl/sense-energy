"""Rescore the same Bolt Tiny fits on a fixed target after a change of time units."""

import os
import time

import numpy as np
from replay import network, replay, tensors, torch
from sampling import OUT, SEEDS, SOURCES, read, save


@torch.inference_mode()
def measure(model, context, target, scale):
    model.eval()
    weights = torch.tensor([0.15] + [0.1] * 7 + [0.15], device=context.device)[None, :, None]
    coeff = 2 * weights.cumsum(1) - 1 - weights
    x = context.reshape(len(context), 112, 3).mean(-1)
    y = target.reshape(len(context), 16, 3).mean(-1)
    estimates = []
    for a, f in ((x, 1), (torch.repeat_interleave(x, 3, dim=1), 3), (context, 3)):
        vals = []
        for start in range(0, len(a), 512):
            sel = slice(start, start + 512)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=context.is_cuda):
                q = model(context=a[sel]).quantile_preds[:, :, 5 * f : 21 * f]
            q = q.float().sort(1).values.reshape(len(q), 9, 16, f).mean(3)
            cr = (((q - y[sel, None]).abs() - q * coeff) * weights).sum(1).mean(1)
            mae = (q[:, 4] - y[sel]).abs().mean(1)
            vals.append(100 * torch.stack([cr, mae]) / scale[sel])
        estimates.append(torch.cat(vals, dim=1))
    u = torch.stack(estimates)
    assert torch.isfinite(u).all()
    return u.cpu().numpy()


def main():
    os.umask(0o077)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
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
            print(source, len(ids), len(np.unique(d["j"][ids])), flush=True)
            test = tuple(z[selected] for z in data[1:])
            if not (OUT / f"units_{source}_frozen.npz").exists():
                save("units_" + source + "_frozen", values=measure(net, *test), ids=ids)
            for seed in SEEDS:
                for fold in (0, 1):
                    for period in (0, 1):
                        key = f"{source}_tiny_{seed}_{fold}_{period}"
                        if (OUT / f"units_{key}.npz").exists():
                            continue
                        val, model = replay(net, d, data, fold, period, seed, return_fitted=True)
                        np.testing.assert_array_equal(val, read(key)["score"])
                        losses = measure(model, *test)
                        del model
                        save("units_" + key, values=losses, ids=ids)
                        print(
                            key,
                            round(time.monotonic() - t, 1),
                            round(torch.cuda.max_memory_reserved() / 1e9, 2),
                            losses[:, 0].mean(1).round(3),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
