"""Two Chronos-Bolt checks on the existing five groups, at 70% early origins.

Use the existing grid_{source}_tiny_{840..844}_70.npz data.
Only aggregates are written. No files with model weights or raw predictions.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from allocation import DEST, evaluate, get_views, network, readout
from application import weights
from forward import ordered


def stopping(losses):
    """First minimum before two consecutive failures to improve. Epochs start at 1."""
    best = 0
    assert len(losses) == 16 and np.isfinite(losses).all()
    for i, val in enumerate(losses):
        if val < losses[best]:
            best = i
        if i - best == 2:
            break
    return best + 1


def default_fit(net, views, train, early, seed):
    # AutoGluon fine-tuning hyperparameters. Each record has one allowed origin.
    a, b, y, _ = views
    ctx = torch.where(early[..., None], torch.nn.functional.pad(a, (15, 0), value=torch.nan), b)
    target = torch.where(
        early[..., None],
        torch.nn.functional.pad(y, (15, 0), value=torch.nan),
        torch.nn.functional.pad(y, (0, 15), value=torch.nan),
    )
    ctx, target = (t[train].flatten(0, 1) for t in (ctx, target))
    # Pad the unscored final lead in advance, avoiding a host allocation in forward().
    target = torch.nn.functional.pad(target, (0, 1), value=torch.nan)
    assert (target.isfinite().sum(-1) == 48).all()
    assert torch.equal(target[target.isfinite()], y[train].reshape(-1))
    ids = np.random.default_rng([seed, 4977]).integers(len(ctx), size=(1000, 32))
    rates = torch.arange(1000, 0, -1, device="cuda", dtype=torch.float32) * 1e-8
    rate = rates[0].clone()
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=0.0, fused=True, capturable=True
    )
    net.train()
    samples = torch.as_tensor(ids, device="cuda")
    sample = samples[0].clone()
    graph = torch.cuda.CUDAGraph()

    def masked_loss(x, y):
        # Use the checkpoint quantile loss without an in-place masked assignment.
        encoded, loc_scale, embed, mask = net.encode(x)
        hidden = net.decode(embed, mask, encoded)
        pred = net.output_patch_embedding(hidden).view(len(x), net.num_quantiles, 64)
        obs = net.instance_norm(y, loc_scale)[0][:, None, :]
        observed = obs.isfinite()
        obs = torch.nan_to_num(obs)
        weight = (obs <= pred).float() - net.quantiles[None, :, None]
        loss = 2 * torch.abs((obs - pred) * weight) * observed
        return loss.mean(dim=-2).sum(dim=-1).mean()

    net.eval()
    with torch.no_grad():
        ref = net(context=ctx[sample], target=target[sample]).loss
        torch.testing.assert_close(
            masked_loss(ctx[sample], target[sample]), ref, atol=1e-6, rtol=1e-6
        )
    net.train()

    def step():
        opt.zero_grad(set_to_none=True)
        loss = masked_loss(ctx[sample], target[sample])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return loss

    # Capture the fixed-shape forward, backward and update after four eager steps.
    # Capture records the operations. The first replay executes update five.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(1000):
            rate.copy_(rates[i])
            sample.copy_(samples[i])
            if i < 4:
                loss = step()
            else:
                if i == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        loss = step()
                graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.isfinite(loss)
    assert max(state["step"].item() for state in opt.state.values()) == 1000
    return early[train].flatten()[torch.as_tensor(ids, device="cuda")].float().mean().item()


def stopped_fit(net, views, norm, train, val, bit, early, seed, restore=False):
    # Match the original loss, batching and three forward calls per pair.
    a, b, y, meta = views
    idx = np.flatnonzero(train)
    first, second = (idx, bit[idx]), (idx, 1 - bit[idx])
    ca, cb, ya, yb, both = a[first], b[second], y[first], y[second], early[second]
    assert early[first].all()
    taus = torch.arange(1, 10, device="cuda")[None, None, :] / 10

    def loss(q, target, hist):
        d = target[..., None] - q
        return (
            2
            * torch.maximum(taus * d, (taus - 1) * d).mean((-1, -2))
            / hist.std(-1, correction=0).clamp(min=1e-4)
        )

    rng = np.random.default_rng([seed, 4977])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=True, capturable=True)
    validation = []
    scores = []
    best = None
    finished = False
    for _ in range(16):
        net.train()
        for ids in torch.as_tensor(rng.permutation(len(idx)), device="cuda").split(64):
            opt.zero_grad(set_to_none=True)
            x, z, k = ca[ids], cb[ids], both[ids]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                qa = readout(net, x, meta, 48, 0)
                qb = readout(net, z, meta, 48, 1)
                alt = readout(net, z[:, :336], meta, 48, 0)
                qb = torch.where(k[:, None, None], alt, qb)
                pair_loss = loss(qa, ya[ids], x) + torch.where(
                    k, loss(qb, yb[ids], z[:, :336]), loss(qb, yb[ids], z)
                )
            pair_loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        # The selection rule sees only the validation mean. Continue for the matched control.
        scores.append(evaluate(net, views, norm)["cr"])
        validation.append(scores[-1][val].mean())
        if restore and (best is None or (not finished and validation[-1] < best[0])):
            best = (validation[-1],len(validation),{k:v.detach().clone() for k,v in net.state_dict().items()})
        if restore and len(validation)-best[1]>=2:
            finished = True
    epoch = stopping(validation)
    if restore:
        assert epoch == best[1]
        net.load_state_dict(best[2])
    return epoch, scores[epoch - 1], scores[-1]


def report(data, setting, train, held, group, days):
    m = np.column_stack((train.reshape(-1, 2), held.reshape(-1, 2)))
    assert np.isfinite(m).all()
    w = weights(group.repeat(2), days.ravel(), np.column_stack([m, np.ones(len(m))]))
    sim = w[:, :4] / w[:, 4:]
    a, b, c, d = np.vstack([m.mean(0), sim]).T
    r, h = 100 * (1 - b / a), 100 * (1 - d / c)
    row = dict(data=data, setting=setting)
    for name, x in dict(
        train_a=a, train_b=b, held_a=c, held_b=d, mean=(c + d) / 2, reused=r, withheld=h, gap=h - r
    ).items():
        row[name] = x[0]
        row[name + "_lo"], row[name + "_hi"] = np.percentile(x[1:], [2.5, 97.5])
    return row


def run(src, mode):
    raw, norm, site, group, day = ordered(src)
    views = get_views(raw, "issue")
    n = len(raw)
    folds = np.array_split(np.random.default_rng(411089).permutation(n), 5)
    results, details, masks, tests = {}, [], [], []
    for f, test_idx in enumerate(folds):
        seed = 840 + f
        test = np.isin(np.arange(n), test_idx)
        with np.load(DEST / f"grid_{src}_tiny_{seed}_70.npz") as grid:
            for name, values in dict(site=site, group=group, day=day, train=~test).items():
                np.testing.assert_array_equal(grid[name], values)
            bit = grid["bit"].astype(int)
            common = (~grid["tagged"]) & ~test
        val = np.zeros(n, dtype=bool)
        if mode == "stop":
            val[folds[(f + 1) % 5]] = True
        train = ~(test | val)
        assert not (val & test).any()
        idx = np.flatnonzero(train)
        # Reapply the same assignment rule to the smaller training set.
        chosen = np.random.default_rng([seed, 59677]).permutation(idx)[: round(0.4 * len(idx))]
        if mode == "default":
            np.testing.assert_array_equal(np.sort(chosen), np.flatnonzero(common))
        early = np.arange(2)[None, :] == bit[:, None]
        early[chosen] = True
        early = torch.as_tensor(early, device="cuda")
        frac = early[train].float().mean().item()
        assert abs(frac - 0.70) < 0.001
        torch.manual_seed(seed + 40100)
        net = network("tiny")
        if mode == "default":
            frac = default_fit(net, views, train, early, seed)
            results.setdefault("default", []).append(evaluate(net, views, norm)["cr"])
            epoch = None
        else:
            epoch, selected, final = stopped_fit(net, views, norm, train, val, bit, early, seed)
            results.setdefault("selected", []).append(selected)
            results.setdefault("matched16", []).append(final)
        details.append(
            dict(
                data=src,
                mode=mode,
                fold=f + 1,
                n_train=train.sum(),
                n_val=val.sum(),
                n_test=test.sum(),
                share=frac,
                epoch=epoch,
            )
        )
        print(details[-1], flush=True)
        masks.append(train)
        tests.append(test)
        del net
    m, t = np.stack(masks), np.stack(tests)
    assert (m.sum(0) == (4 if mode == "default" else 3)).all()
    assert (t.sum(0) == 1).all() and not (m & t).any()
    rows = []
    for setting, arr in results.items():
        reused = np.einsum("ij,ijkl->jkl", m, np.stack(arr)) / m.sum(0)[:, None, None]
        held = np.einsum("ij,ijkl->jkl", t, np.stack(arr))
        rows.append(report(src, setting, reused, held, group, day))
    print(
        pd.DataFrame(rows)[
            ["data", "setting", "mean", "reused", "withheld", "gap", "gap_lo", "gap_hi"]
        ]
    )
    for suffix, items in [("scores", rows), ("folds", details)]:
        pd.DataFrame(items).to_csv(DEST / f"bolt_{src}_{mode}_{suffix}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["uci"], default="uci")
    parser.add_argument("--mode", choices=["default", "stop"], required=True)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0" and torch.cuda.device_count() == 1, (
        "Expose just one GPU."
    )
    run(args.source, args.mode)
