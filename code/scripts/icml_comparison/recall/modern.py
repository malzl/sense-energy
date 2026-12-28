"""Chronos-2. Match the earlier issue-time experiment, its folds and assignments."""

import os
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from chronos.chronos2 import Chronos2Model
from allocation import metrics
from forward import ordered
from pairs import DEST

REGISTERS = DEST
ROOT = (
    Path.home()
    / ".cache/huggingface/hub/models--amazon--chronos-2/snapshots/29ec3766d36d6f73f0696f85560a422f50e8498c"
)
SOURCES = ("sense", "uci")
EPOCHS = (0, 1, 2, 4, 8, 16)


def metadata(src, seed, share):
    raw, norm, site, group, day = ordered(src)
    n = len(site)
    bit = np.load(REGISTERS / f"register_{src}_tiny_{seed}_issue.npy").astype(int)
    assert bit.shape == (n,) and set(bit) == {0, 1} and np.isfinite(raw).all()
    train = np.ones(n, dtype=bool)
    if seed != 718:
        train[np.array_split(np.random.default_rng(411089).permutation(n), 5)[seed - 840]] = False
    ids = np.flatnonzero(train)
    tagged = train.copy()
    # Both dates in these pairs use the earlier forecast. A balanced pair uses each once.
    common = np.random.default_rng([seed, 59677]).permutation(len(ids))[
        : round((share - 50) * 0.02 * len(ids))
    ]
    tagged[ids[common]] = False
    early = (bit[:, None] == np.arange(2)) | (~tagged[:, None])
    assert abs(early[train].mean() - share / 100) < 0.001
    return (
        raw,
        norm,
        early,
        dict(bit=bit, train=train, tagged=tagged, site=site, group=group, day=day),
    )


def setup(raw, early):
    # Histories are right aligned. A NaN occupies no model input and no target.
    filled = np.full((*raw.shape[:2], 351), np.nan, dtype="f")
    filled[:, :, 15:] = raw[:, :, :336]
    x = np.where(early[:, :, None], filled, raw[:, :, :351])
    index = early.astype(int) * 15
    y = raw[:, :, 351:]
    scale = np.maximum(1.0e-4, np.nanstd(x, axis=-1))
    np.testing.assert_array_equal(x[early][:, 15:], raw[early][:, :336])
    np.testing.assert_array_equal(x[~early], raw[~early][:, :351])
    return x, index, y, scale


def output(model, x, start):
    # One independent group per history. Both tasks request the same four output patches.
    p = model(
        context=x, num_output_patches=4, group_ids=torch.arange(len(x), device=x.device)
    ).quantile_preds
    q = p[:, 2:20:2, :].float()
    ix = start[:, None, None] + torch.arange(48, device=x.device)[None, None, :]
    return q.gather(2, ix.expand(-1, 9, -1)).transpose(1, 2)


@torch.inference_mode()
def evaluate(model, raw, norm, device):
    model.eval()
    preds = []
    for a in (True, False):
        x, idx, y, _ = setup(raw, np.full(raw.shape[:2], a))
        xi = torch.as_tensor(x, device=device).flatten(0, 1)
        ix = torch.as_tensor(idx, device=device).flatten()
        pred = []
        for i in range(0, len(ix), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = output(model, xi[i : i + 128], ix[i : i + 128])
            pred.append(p)
        preds.append(torch.cat(pred).view(len(raw), 2, 48, 9).cpu().numpy())
    return metrics(np.stack(preds, 2), y, norm)["cr"]


def run(src, share, seed, rate, bs):
    f = DEST / f"modern_{src}_{seed}_{share}_{rate}.npz"
    st = time.monotonic()
    raw, norm, early, d = metadata(src, seed, share)
    raw = raw.astype("f")
    sel = d["train"]
    arrays = setup(raw[sel], early[sel])
    device = "cuda"
    data = [torch.as_tensor(a, device=device) for a in arrays]
    batch = [t[:bs].clone() for t in data]
    use = torch.ones(bs, device=device)
    torch.manual_seed(seed + 40100)
    model = Chronos2Model.from_pretrained(str(ROOT), local_files_only=True).cuda()
    np.testing.assert_allclose(model.quantiles.cpu().numpy()[2:20:2], np.arange(1, 10) / 10)
    print(
        src, seed, share, rate, "parameters", sum(p.numel() for p in model.parameters()), flush=True
    )
    opt = torch.optim.AdamW(model.parameters(), lr=10.0 ** (-rate), fused=True, capturable=True)
    rng = np.random.default_rng([seed, 4977])
    tau = torch.arange(1, 10, device=device) / 10
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        x, idx, y, scale = batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = output(model, x.flatten(0, 1), idx.flatten()).view(bs, 2, 48, 9)
            diff = y[:, :, :, None] - p
            per = 2 * torch.maximum(tau * diff, (tau - 1) * diff).mean((-1, -2)) / scale
            loss = (per.sum(1) * use).sum() / use.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    count = 0
    for epoch in range(max(EPOCHS) + 1):
        if epoch:
            model.train()
            for chunk in torch.as_tensor(rng.permutation(len(data[0])), device=device).split(bs):
                size = len(chunk)
                use[:size].fill_(1)
                use[size:].zero_()
                for b, x in zip(batch, data):
                    b[:size].copy_(x[chunk])
                if count < 4:
                    step()
                else:
                    if count == 4:
                        with torch.cuda.graph(graph):
                            step()
                    graph.replay()
                count += 1
        if epoch in EPOCHS:
            cr = evaluate(model, raw, norm, device)
            assert np.isfinite(cr).all()
            d[f"cr_{epoch}"] = cr
            print(
                src,
                seed,
                share,
                rate,
                epoch,
                round(time.monotonic() - st, 2),
                "maxMiB",
                round(torch.cuda.max_memory_allocated() / (2**20)),
                np.round(cr.mean((0, 1)), 4),
                flush=True,
            )
    assert all(v["step"].item() == count for v in opt.state.values())
    np.savez(f, **d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=[718, 840, 841, 842, 843, 844], default=[718]
    )
    parser.add_argument("--shares", type=int, nargs="+", choices=[50, 70], default=[50])
    parser.add_argument("--rates", type=int, nargs="+", choices=[5, 6], default=[6, 5])
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    DEST.mkdir(parents=True, exist_ok=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for rate in args.rates:
            for share in args.shares:
                for seed in args.seeds:
                    for src in args.sources:
                        run(src, share, seed, rate, args.batch)
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
