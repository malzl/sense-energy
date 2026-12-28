"""Issue-time audit on sparse assigned windows in a varying training stream."""

import argparse
import hashlib
import os
import secrets
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from allocation import DEST, evaluate, get_views, network, pair
from diagnosis import boundary, contrast, distance
from inputs import ROOT
from sampling import read

KEYS = Path(os.getenv("VARY_REGISTERS", ROOT / "vary_registers")).expanduser()
SOURCES = ("uci",)
SEEDS = (4522, 4523, 4524)
NPAIRS = {"uci": 1200}
ALPHA = 0.05 / 512


def register(src, seed, fresh=False):
    key = KEYS / f"vary_register_{src}_{seed}.npy"
    size = NPAIRS[src]
    if fresh:
        KEYS.mkdir(parents=True, exist_ok=True)
        values = np.unpackbits(np.frombuffer(secrets.token_bytes((size + 7) // 8), dtype="u1"))[
            :size
        ]
        with key.open("xb") as f:
            np.save(f, values)
    signs = np.load(key)
    assert signs.shape == (size,) and set(signs) == {0, 1}
    print(key.name, hashlib.sha256(key.read_bytes()).hexdigest(), flush=True)
    return signs.astype(int)


def background(source):
    d = read(source)
    cutoff = int(d["ends"][0]) - 336
    bank = d["x"][:, :cutoff]
    bad = np.pad((~np.isfinite(bank)).cumsum(1), ((0, 0), (1, 0)))
    j, start = np.where(bad[:, 399:] == bad[:, :-399])
    assert (start.max() + 399) <= cutoff
    return bank, j, start


def trainmask(n, seed):
    mask = np.zeros(n, bool)
    mask[np.random.default_rng([seed, 40268]).permutation(n)[: round(0.8 * n)]] = True
    return mask


def sample(bank, raw, bit, mask, seed, epoch, varied):
    """Prepare two balanced task examples per row. All windows have real targets."""
    i = np.flatnonzero(mask)
    n = len(i)
    order = bit[i, None] ^ np.arange(2)
    audit = raw[i[:, None], order]
    x, js, start = bank
    rng = np.random.default_rng([seed, 9812, epoch])
    h = rng.integers(len(js), size=(9 * n, 2))
    past = x[js[h][:, :, None], start[h][:, :, None] + np.arange(399)]
    windows = np.concatenate([audit, past], 0)
    assert windows.shape == (10 * n, 2, 399) and np.isfinite(windows).all()
    # Draw independently of the signs. The same lengths and offsets occur in
    # both arms except that the assigned windows are reset in the fixed arm.
    length = rng.integers(96, 337, size=(10 * n, 2))
    gap = rng.integers(0, 8, size=(10 * n, 2)) + np.array([8, 0])
    length[:n] = length[:n][np.arange(n)[:, None], order]
    if not varied:
        length[:n] = 336
        gap[:n] = [15, 0]
    # The aligned window begins at step zero. The first target is step 351.
    # Both tasks have a common reference point 336 for history scaling.
    y = windows[:, :, 351:].copy()
    positions = np.arange(351)[None, None, :]
    observed = positions >= 336 - length[:, :, None]
    normalised = np.where(observed, windows[:, :, :351], np.nan)[:, :, :336]
    scale = np.maximum(1.0e-4, np.nanstd(normalised, axis=-1))
    # Shift the last observed value to the rightmost model position.
    missing = positions < gap[:, :, None] + 336 - length[:, :, None]
    take = np.maximum(0, positions - gap[:, :, None])
    c = np.take_along_axis(windows, take, axis=2)
    c[missing] = np.nan
    assert np.all(np.isfinite(c).sum(2) == length + 15 - gap)
    assert np.array_equal(
        c[:, :, -1], np.take_along_axis(windows, (350 - gap)[:, :, None], axis=2)[:, :, 0]
    )
    assert np.array_equal(y[:n], raw[i[:, None], order, 351:])
    assert (gap[:, 0] >= 8).all() and (gap[:, 1] < 8).all()
    index = np.random.default_rng([seed, 4977, epoch]).permutation(len(windows))
    return (c[index], y[index], scale[index], gap[index])


def run(src, seed, varied, raw, norm, bank, bit):
    t0 = time.monotonic()
    n = len(raw)
    mask = trainmask(n, seed)
    assert len(bit) == n
    torch.manual_seed(seed + 40100)
    net = network("tiny")
    opt = torch.optim.AdamW(net.parameters(), lr=1.0e-4, fused=True)
    views = get_views(raw, "issue")
    tau = torch.arange(1, 10, device="cuda")[None, None, :] / 10
    ix = torch.arange(48, device="cuda")
    data = dict(bit=bit, train=mask)
    fit_seconds = 0.0
    for e in [1, 2]:
        c, y, scale, gap = (
            torch.as_tensor(w, device="cuda") for w in sample(bank, raw, bit, mask, seed, e, varied)
        )
        net.train()
        torch.cuda.synchronize()
        t1 = time.monotonic()
        for start in range(0, len(c), 64):
            sl = slice(start, start + 64)
            opt.zero_grad(set_to_none=True)
            ctx = c[sl].flatten(0, 1)
            truth = y[sl].flatten(0, 1)
            offset = gap[sl].flatten()[:, None] + ix[None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = net(context=ctx).quantile_preds
                q = q.transpose(1, 2).float().gather(1, offset[:, :, None].expand(-1, -1, 9))
                d = truth[:, :, None] - q
                a = 2 * torch.maximum(tau * d, (tau - 1) * d).mean((-1, -2))
                objective = (a / scale[sl].flatten()).view(-1, 2).sum(1).mean()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        fit_seconds += time.monotonic() - t1
        cr = evaluate(net, views, norm)["cr"]
        assert np.isfinite(cr).all() and cr.shape == (n, 2, 2)
        data[f"cr_{e}"] = cr
        signed = contrast(cr[mask], bit[mask])
        print(
            src,
            seed,
            "variable" if varied else "fixed",
            e,
            mask.sum(),
            round((signed > 0).mean(), 5),
            round(signed.mean(), 5),
            "fit_s",
            round(fit_seconds, 2),
            "elapsed_s",
            round(time.monotonic() - t0, 2),
            "peak_MiB",
            torch.cuda.max_memory_reserved() / 2**20,
            flush=True,
        )
    assert all(v["step"].item() == 2 * ((10 * mask.sum() + 63) // 64) for v in opt.state.values())
    np.savez(DEST / f"vary_{src}_{seed}_{int(varied)}.npz", **data)


def collect(sources, alpha, partial=False):
    from scipy.stats import binom

    rows = []
    for src in sources:
        for seed in SEEDS:
            for varied in [False, True]:
                f = DEST / f"vary_{src}_{seed}_{int(varied)}.npz"
                if partial and not f.exists():
                    continue
                with np.load(f) as a:
                    d = dict(a)
                mask = d["train"]
                bit = d["bit"]
                assert np.array_equal(mask, trainmask(len(bit), seed))
                assert np.array_equal(bit, np.load(KEYS / f"vary_register_{src}_{seed}.npy"))
                for e in [1, 2]:
                    for label, k in [("assigned", mask), ("withheld", ~mask)]:
                        y = d[f"cr_{e}"][k]
                        x = contrast(y, bit[k])
                        n = len(x)
                        c = boundary(n, alpha)
                        val, order, s = distance(x, c, True)
                        h = int(s[(order > np.r_[order[1:], 0])].max(initial=0))
                        p = min(
                            1.0, binom.sf((n + h - 1) // 2, n, 0.5) + binom.sf((n + h) // 2, n, 0.5)
                        )
                        rows.append(
                            dict(
                                data=src,
                                seed=seed,
                                regime="variable" if varied else "fixed",
                                epoch=e,
                                subset=label,
                                n=n,
                                correct=int((x > 0).sum()),
                                ties=int((x == 0).sum()),
                                recovered=100 * np.mean(x > 0),
                                mean=x.mean(),
                                independent=y.mean(),
                                advantage=50 * x.mean() / y.mean(),
                                relative=100 * val / n / y.mean(),
                                threshold=c,
                                maximum=h,
                                cert=val / n,
                                p=p,
                                alpha=alpha,
                            )
                        )
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    if not partial:
        assert len(tab) == len(sources) * 24
        tab.to_csv(DEST / "vary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fresh", "train", "collect", "partial"])
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--alpha", type=float, default=ALPHA)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.action in ("collect", "partial"):
        collect(args.sources, args.alpha, args.action == "partial")
        return
    if args.action == "train":
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
        torch.cuda.set_per_process_memory_fraction(
            7.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
        )
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
    for src in args.sources:
        if args.action == "train":
            raw, norm = pair(src)[:2]
            bank = background(src)
        for seed in SEEDS:
            bit = register(src, seed, args.action == "fresh")
            if args.action == "train":
                for varied in [False, True]:
                    run(src, seed, varied, raw, norm, bank, bit)


if __name__ == "__main__":
    os.umask(0o077)
    main()
