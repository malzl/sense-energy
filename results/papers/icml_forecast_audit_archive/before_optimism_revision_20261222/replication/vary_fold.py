"""Fivefold same-date comparison under dilution by earlier rolling windows."""

import argparse
import os
import time

import numpy as np
import torch
from allocation import DEST, evaluate, get_views, network
from forward import ordered
from inputs import REGISTERS
from sampling import read

KEYS = REGISTERS
SOURCES = ("uci",)
FOLDS = range(840, 845)
PASSES = (1, 2, 4, 8, 16)
ARMS = ("variable", "fixed", "undiluted", "variable_alone")
NPAIRS = {"uci": 1200}


def fold(n, seed):
    keep = np.ones(n, bool)
    hold = np.array_split(np.random.default_rng(411089).permutation(n), 5)[seed - 840]
    keep[hold] = False
    ids = np.flatnonzero(keep)
    early_both = np.random.default_rng([seed, 59677]).permutation(len(ids))[: round(0.4 * len(ids))]
    balanced = keep.copy()
    balanced[ids[early_both]] = False
    return keep, balanced


def background(src, day):
    d = read(src)
    end = (int(d["ends"][0]) + 15) // 48
    cutoff = (end - 365) * 48 - 351
    assert 399 <= cutoff <= int(day.min()) * 48 - 351
    x = d["x"][:, :cutoff]
    bad = np.pad((~np.isfinite(x)).cumsum(1), ((0, 0), (1, 0)))
    j, start = np.where(bad[:, 399:] == bad[:, :-399])
    assert start.max() + 399 <= cutoff and len(np.unique(j)) == len(x)
    print(src, "complete earlier windows", len(j), flush=True)
    return x, j, start


def signs(src, seed):
    b = np.load(KEYS / f"register_{src}_tiny_{seed}_issue.npy").astype(int)
    assert b.shape == (NPAIRS[src],) and set(b) == {0, 1}
    return b


def sample(bank, raw, bit, seed, epoch, arm):
    """Match target days across schedules and historical windows within each comparison."""
    keep, balanced = fold(len(raw), seed)
    i = np.flatnonzero(keep)
    n = len(i)
    order = bit[i, None] ^ np.arange(2)
    audit = raw[i[:, None], order]
    x, js, start = bank
    rng = np.random.default_rng([seed, 9812, epoch])
    h = rng.integers(len(js), size=(9 * n, 2))
    past = x[js[h][:, :, None], start[h][:, :, None] + np.arange(399)]
    windows = np.concatenate([audit, past], 0)
    assert np.isfinite(windows).all() and windows.shape == (10 * n, 2, 399)
    length = rng.integers(96, 337, size=(10 * n, 2))
    length[:n] = length[:n][np.arange(n)[:, None], order]
    # One early task per pair plus an additional early task on 40% of
    # audit pairs and 40% of background pairs. Compensate for rounding.
    early = np.ones((10 * n, 2), bool)
    early[:, 1] = False
    early[:n, 1] = ~balanced[i]
    n_extra = 4 * n - int(early[:n, 1].sum())
    early[n + rng.permutation(9 * n)[:n_extra], 1] = True
    assert early.sum() == 14 * n and abs(early[:n].sum() - 1.4 * n) <= 0.5
    gap = rng.integers(0, 8, size=(10 * n, 2)) + 8 * early
    if arm in ("fixed", "undiluted"):
        length[:n] = 336
        gap[:n] = 15 * early[:n]
    else:
        assert arm in ("variable", "variable_alone")
    assert np.array_equal(gap >= 8, early)
    y = windows[:, :, 351:].copy()
    positions = np.arange(351)[None, None, :]
    observed = positions[:, :, :336] >= 336 - length[:, :, None]
    scale = np.maximum(1.0e-4, np.nanstd(np.where(observed, windows[:, :, :336], np.nan), axis=-1))
    take = np.maximum(0, positions - gap[:, :, None])
    c = np.take_along_axis(windows, take, axis=2)
    c[positions < gap[:, :, None] + 336 - length[:, :, None]] = np.nan
    assert np.all(np.isfinite(c).sum(2) == length + 15 - gap)
    assert np.array_equal(
        c[:, :, -1], np.take_along_axis(windows, (350 - gap)[:, :, None], axis=2)[:, :, 0]
    )
    assert np.array_equal(y[:n], raw[i[:, None], order, 351:])
    data = np.concatenate((c, y, scale[:, :, None], gap[:, :, None]), axis=2, dtype=np.float32)
    index = np.random.default_rng([seed, 4977, epoch]).permutation(len(data))
    # Preserve the order of the assigned pairs when removing the background.
    if arm in ("undiluted", "variable_alone"):
        index = index[index < n]
        assert len(index) == n
    return data[index]


def fname(src, seed, arm):
    return DEST / f"vary_fold_{src}_{seed}_{arm}_{max(PASSES)}.npz"


def train(src, seed, arm, raw, norm, bank, return_fit=False):
    output = fname(src, seed, arm)
    bit = signs(src, seed)
    keep, balanced = fold(len(raw), seed)
    if output.exists() and not return_fit:
        with np.load(output) as old:
            np.testing.assert_array_equal(old["bit"], bit)
            np.testing.assert_array_equal(old["train"], keep)
            np.testing.assert_array_equal(old["tagged"], balanced)
            for e in PASSES:
                saved = old[f"cr_{e}"]
                assert (
                    saved.shape == (len(raw), 2, 2)
                    and np.isfinite(saved).all()
                    and (saved >= 0).all()
                )
        return
    t = time.monotonic()
    torch.manual_seed(seed + 40100)
    net = network("tiny")
    opt = torch.optim.AdamW(net.parameters(), lr=1.0e-4, fused=True, capturable=True)
    views = get_views(raw, "issue")
    tau = torch.arange(1, 10, device="cuda")[None, None, :] / 10
    ix = torch.arange(48, device="cuda")
    data = dict(bit=bit, train=keep, tagged=balanced)
    batch = torch.zeros((64, 2, 401), device="cuda")
    use = torch.ones(64, device="cuda")
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        a = batch.view(-1, 401)
        offset = a[:, 400, None].long() + ix[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = net(context=a[:, :351]).quantile_preds
            q = q.transpose(1, 2).float().gather(1, offset[:, :, None].expand(-1, -1, 9))
            d = a[:, 351:399, None] - q
            losses = 2 * torch.maximum(tau * d, (tau - 1) * d).mean((-1, -2))
            objective = ((losses / a[:, 399]).view(-1, 2).sum(1) * use).sum() / use.sum()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    count = 0
    for e in range(1, max(PASSES) + 1):
        inputs = torch.as_tensor(sample(bank, raw, bit, seed, e, arm), device="cuda")
        net.train()
        for u in inputs.split(64):
            batch[: len(u)].copy_(u)
            use[: len(u)].fill_(1)
            use[len(u) :].fill_(0)
            if count < 4:
                step()
            else:
                if count == 4:
                    with torch.cuda.graph(graph):
                        step()
                graph.replay()
            count += 1
        torch.cuda.synchronize()
        if e in PASSES:
            cr = evaluate(net, views, norm)["cr"]
            assert np.isfinite(cr).all() and (cr >= 0).all() and cr.shape == (len(raw), 2, 2)
            data[f"cr_{e}"] = cr
        print(
            src,
            seed,
            arm,
            e,
            "seconds",
            round(time.monotonic() - t, 2),
            "peak_MiB",
            torch.cuda.max_memory_reserved() / 2**20,
            flush=True,
        )
    multiplier = 1 if arm in ("undiluted", "variable_alone") else 10
    assert count == max(PASSES) * ((multiplier * keep.sum() + 63) // 64)
    assert all(v["step"].item() == count for v in opt.state.values())
    if return_fit:
        return net, data
    partial = output.with_suffix(f".{os.getpid()}.partial")
    with partial.open("xb") as f:
        np.savez(f, **data)
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        7.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    for arm in args.arms:
        for src in args.sources:
            raw, norm, _, _, day = ordered(src)
            assert len(raw) == NPAIRS[src]
            bank = background(src, day)
            for seed in FOLDS:
                train(src, seed, arm, raw, norm, bank)


if __name__ == "__main__":
    os.umask(0o077)
    main()
