"""Fit Chronos-Bolt Tiny on the public electricity panel."""

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from timing_design import EARLY_MODES, MODES, SEEDS, STEPS, TIMES, assign, layout, reassign

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forward import later, ordered
from inputs import DEST, check, paths
from models import network

BATCH = 128


def sample(source):
    raw, scale, j, _, day = ordered(source)
    blocks = []
    for site, wd in np.unique(np.stack([j, day[:, 0] % 7], axis=1), axis=0):
        ids = np.flatnonzero((j == site) & (day[:, 0] % 7 == wd))
        blocks.extend(ids[: len(ids) // 2 * 2].reshape(-1, 2))
    ids = np.array(blocks).ravel()
    assert len(set(ids)) == len(ids)
    assert np.all(j[ids[::2]] == j[ids[1::2]])
    assert np.all(np.diff(day[ids].reshape(-1, 4), axis=1) >= 9)
    xx, j2, sc, _, dd = later(source)
    print(
        source,
        len(ids) // 2,
        "blocks",
        len(np.unique(j[ids])),
        "series",
        len(j2),
        "later cases",
        flush=True,
    )
    return (raw[ids].reshape(-1, 399), np.repeat(scale[ids], 2), day[ids].ravel()), (
        xx.reshape(-1, 399)[: len(j2)],
        sc,
        dd,
    )


def data(args, mode, device="cuda"):
    raw, norm, days = args
    ctx, offset = layout(raw, mode)
    assert np.isfinite(raw).all() and (norm > 0).all()
    return tuple(
        torch.as_tensor(a, device=device, dtype=torch.float32)
        for a in (
            ctx,
            raw[:, 351:],
            np.maximum(raw[:, :336].astype(float).std(1), 1.0e-4),
            norm,
            offset,
        )
    )


@torch.inference_mode()
def score(net, ds):
    ctx, y, _, norm, offset = ds
    qweights = torch.tensor([0.15] + [0.10] * 7 + [0.15], device=ctx.device)
    coeff = 2 * qweights.cumsum(0) - qweights - 1.0
    net.eval()
    out = []
    for k, t in enumerate(offset.tolist()):
        pred = []
        for a, b in zip(ctx[:, k].split(512), y.split(512), strict=True):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.device.type == "cuda"):
                q = net(context=a).quantile_preds
            q = q[:, :, int(t) : int(t) + 48].float().transpose(1, 2).sort(-1)[0]
            pred.append((((q - b[:, :, None]).abs() - q * coeff) * qweights).sum(-1).mean(1))
        out.append(100 * torch.cat(pred).double() / norm)
    scores = torch.stack(out, 1).cpu().numpy()
    assert np.isfinite(scores).all() and scores.min() >= -1.0e-6
    return scores


def train(net0, tr, te, assigned, fold, seed, h):
    device = tr[0].device
    torch.manual_seed(19723 + seed * 4 + h)
    net = copy.deepcopy(net0)
    opt = torch.optim.AdamW(
        net.parameters(), lr=1.0e-4, fused=True, capturable=device.type == "cuda"
    )
    keep = np.where(fold != h)[0]
    ctx, y, scale, _, offset = tr
    arr = torch.cat(
        (ctx[keep, assigned[keep]], y[keep], scale[keep, None], offset[assigned[keep], None]), 1
    )
    assert arr.shape == (len(keep), 401)
    a = arr[:BATCH].clone()
    use = torch.ones(BATCH, device=device)
    levels = torch.arange(1, 10, device=device)[None, None, :] / 10
    idx = torch.arange(48, device=device)[None, :]

    def step():
        opt.zero_grad(set_to_none=True)
        slots = idx + a[:, 400, None].long()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.device.type == "cuda"):
            p = net(context=a[:, :351]).quantile_preds
            q = p.transpose(1, 2).float().gather(1, slots[:, :, None].expand(-1, -1, 9))
            d = a[:, 351:399, None] - q
            loss = 2 * torch.maximum(levels * d, (levels - 1) * d).mean((-1, -2))
            obj = (use * loss / a[:, 399]).sum() / use.sum()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    out = {}
    updates = 0
    graph = torch.cuda.CUDAGraph() if device.type == "cuda" else None
    for e in range(1, max(STEPS) + 1):
        net.train()
        order = np.random.default_rng([1798, seed, h, e]).permutation(len(keep))
        for batch in arr[order].split(BATCH):
            a[: len(batch)].copy_(batch)
            use[: len(batch)].fill_(1)
            use[len(batch) :].fill_(0)
            if graph is None or updates < 4:
                step()
            else:
                if updates == 4:
                    with torch.cuda.graph(graph):
                        step()
                graph.replay()
            updates += 1
        if e in STEPS:
            out[e] = score(net, tr)
    assert updates == max(STEPS) * ((len(keep) + BATCH - 1) // BATCH)
    assert all(v["step"].item() == updates for v in opt.state.values())
    return out, None if te is None else score(net, te).mean(0)


def run(source, tr, te, net, mode, seed, folder, early):
    started = time.monotonic()
    assigned, fold = (reassign if early else assign)(len(tr[0]), seed)
    if not early:
        assert np.all(np.sort(assigned.reshape(-1, 4), axis=1) == np.arange(4))
    results = []
    for h in range(4):
        scores, later = train(net, tr, te, assigned, fold, seed, h)
        for e, sc in scores.items():
            for used in (False, True):
                for i, j in np.ndindex(4, 4):
                    keep = ((fold != h) == used) & (assigned == i)
                    results.append(
                        dict(
                            source=source,
                            mode=mode,
                            seed=seed,
                            fold=h,
                            epoch=e,
                            used=used,
                            assigned=TIMES[i],
                            evaluated=TIMES[j],
                            n=keep.sum(),
                            crps=sc[keep, j].mean(),
                            later=later[j] if e == max(STEPS) else np.nan,
                        )
                    )
        print(
            source, mode, seed, h, round(time.monotonic() - started, 1), later.round(3), flush=True
        )
    path = folder / f"{source}_{mode}_{seed}.csv"
    pd.DataFrame(results).to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--schedule", choices=("balanced", "early"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.device == "cuda":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
        torch.cuda.set_per_process_memory_fraction(
            6.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        net = network("tiny").eval()
    else:
        from chronos.chronos_bolt import ChronosBoltModelForForecasting

        check(["bolt"])
        net = (
            ChronosBoltModelForForecasting.from_pretrained(
                str(paths()["BOLT_TINY"]), local_files_only=True
            )
            .cpu()
            .eval()
        )
    assert sum(p.numel() for p in net.parameters()) == 8652672
    tr, te = sample("uci")
    assert len(tr[0]) == 1920 and len(te[0]) == 27760
    early = args.schedule == "early"
    folder = DEST / "issue_times" / ("early" if early else "bolt")
    folder.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for mode in EARLY_MODES if early else MODES:
            run(
                "uci",
                data(tr, mode, args.device),
                data(te, mode, args.device),
                net,
                mode,
                seed,
                folder,
                early,
            )


if __name__ == "__main__":
    main()
