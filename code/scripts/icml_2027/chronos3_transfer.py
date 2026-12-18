"""Additional Chronos-3 Base experiment on the two earlier samples, local GPU only."""

import argparse
import copy
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline
from experiments import OUT, boot, panel
from trials import make

VERSION = "82143e8cca0640097599f53020829e66423e1f20"
MODEL = Path.home() / ".cache/huggingface/hub/models--amazon--chronos-3-base/snapshots" / VERSION
DOSES = [1, 4, 16]
SEEDS = [137, 269, 521]
TASKS = ["steps", "mean", "peak"]


def prep(src):
    with patch("trials.panel", lambda s, final, raw: panel(s, False, True)):
        data = make(src, False)
    f = data["train"]
    j = np.unique(data["series"][f], return_inverse=True)[1]
    bank = []
    for offset in (0, 15):
        for key in ("prior", "x"):
            a = torch.as_tensor(data[key][f], dtype=torch.float32, device="cuda")
            z = torch.full((len(a), 414), torch.nan, device="cuda")
            z[:, 15 - offset : 351] = a[:, : 336 + offset]
            z[:, 366 - offset : 414 - offset] = a[:, -48:]
            assert torch.isfinite(z[:, 351:]).sum(-1).eq(48).all()
            bank.append(z)
    assert torch.equal(bank[1][:, -48:], bank[3][:, 351:399])
    return torch.stack(bank, 1), (data["scale"][f], data["day"][f], j, data["groups"][f])


@torch.no_grad()
def scores(net, bank, scale, weights):
    net.eval()
    y = bank[:, 1, -48:].cpu().numpy().astype(float)
    factor = 2 * weights.cumsum() - weights - 1

    def crps(q, obs):
        q = q.float().cpu().numpy().astype(float)
        assert np.isfinite(q).all()
        assert (np.diff(q, axis=-1) >= -1e-5).all()
        return ((np.abs(q - obs[..., None]) - q * factor) * weights).sum(-1)

    result = []
    for pos, k in [(15, 1), (0, 3)]:
        mask = torch.zeros(1, 1, 64, device="cuda")
        mask[:, :, pos : pos + 48] = 1.0
        qs, ag = [], []
        for a in bank[:, k, :351].split(64):
            o = net(context=a, num_output_patches=4, aggregation_mask=mask.expand(len(a), 1, -1))
            qs.append(o.quantile_preds[:, :, pos : pos + 48].transpose(1, 2))
            ag.append(o.aggregate_preds[:, 0, :2])
        b = torch.cat(ag)
        vals = np.stack(
            [
                crps(torch.cat(qs), y).mean(1),
                crps(b[:, 0] / 48, y.mean(1)),
                crps(b[:, 1], y.max(1)),
            ],
            axis=1,
        )
        result.append(vals / scale[:, None])
    return np.stack(result, 1)


def report(src, meta, out):
    _, day, j, g = meta
    rows = []
    for seed, block in [*out.items(), ("mean", np.mean(list(out.values()), axis=0))]:
        for d, res in zip(DOSES, block, strict=True):
            for m, name in enumerate(TASKS):
                rr = res[:, :, 0, m] - res[:, :, 1, m]
                c = rr[:, 0] - rr[:, 1] - rr[:, 2] + rr[:, 3]
                mat = np.column_stack([rr, c, res[:, :, :, m].reshape(len(j), -1)])
                site, reps = boot(mat, day, j, g, draws=2000, block=28)
                lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
                for col, label in enumerate(
                    ["PE", "XE", "PL", "XL", "C"]
                    + [z + "_" + o for z in ("PE", "XE", "PL", "XL") for o in ("E", "L")]
                ):
                    rows.append(
                        dict(
                            seed=seed,
                            dose=d,
                            task=name,
                            stat=label,
                            cases=len(j),
                            series=len(site),
                            estimate=site[:, col].mean(),
                            low=lo[col],
                            high=hi[col],
                            positive=int((site[:, col] > 0).sum()),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"chronos3_{src}.csv", index=False, float_format="%.12g")
    print(
        df.query("seed=='mean' and dose==16 and stat in ['PE','XE','XL','C']")
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def fit(src, base, weights):
    bank, meta = prep(src)
    n = len(bank)
    print(src, n, flush=True)
    t0 = time.monotonic()
    out = {}
    net = copy.deepcopy(base).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=True, capturable=True)

    def update(a):
        opt.zero_grad(set_to_none=True)
        loss = net(context=a[:, :351], num_output_patches=4, future_target=a[:, 351:]).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return torch.stack([loss.detach(), norm.detach()])

    def reset():
        net.load_state_dict(base.state_dict())
        for state in opt.state.values():
            for value in state.values():
                value.zero_()

    # Each graph uses the actual batch length and the same underlying optimizer state.
    # Trace with synthetic values only. Check both lengths and their succession.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with torch.cuda.stream(stream):
        for size in sorted({32, n % 32} - {0}, reverse=True):
            x = torch.randn(size, 414, device="cuda")
            x[:, :15] = torch.nan
            x[:, 351:366] = torch.nan
            for _ in range(2):
                update(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                vals = update(x)
            graphs[size] = (x, graph, vals)
        reset()
        eager = torch.stack([update(x) for x, g, v in graphs.values()])
        reset()
        replay = []
        for _x, g, v in graphs.values():
            g.replay()
            replay.append(v.clone())
        torch.testing.assert_close(torch.stack(replay), eager, rtol=0.005, atol=1e-4)
        print(src, "synthetic optimizer check passed", flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    for seed in SEEDS:
        plan = np.random.default_rng(seed).random((4, n)).argsort(axis=0)
        block = np.empty((3, n, 4, 2, 3))
        for m, index in enumerate(plan):
            torch.manual_seed(seed + 5000)
            reset()
            train = bank[torch.arange(n), torch.tensor(index)]
            for epoch in range(1, 17):
                net.train()
                checks = []
                for a in train[torch.randperm(n)].split(32):
                    x, g, v = graphs[len(a)]
                    x.copy_(a)
                    g.replay()
                    checks.append(v.clone())
                assert torch.isfinite(torch.stack(checks)).all()
                if epoch in DOSES:
                    z = scores(net, bank, meta[0], weights)
                    block[DOSES.index(epoch), np.arange(n), index] = z
                    print(src, seed, m, epoch, round(time.monotonic() - t0, 1), flush=True)
        out[seed] = block
    report(src, meta, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", default=["sense", "uci"])
    args = p.parse_args()
    assert os.getenv("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    pipe = Chronos3Pipeline.from_pretrained(str(MODEL), device_map="cuda", dtype=torch.float32)
    print("model parameters", sum(p.numel() for p in pipe.model.parameters()), flush=True)
    levels = np.asarray(pipe.quantiles)
    assert len(levels) == 103
    weights = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])
    OUT.mkdir(exist_ok=True, parents=True)
    for src in args.sources:
        fit(src, pipe.model, weights)
