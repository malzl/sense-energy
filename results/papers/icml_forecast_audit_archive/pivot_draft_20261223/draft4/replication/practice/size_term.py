"""The size term of the gradient estimate: what is left when every target is trained at both origins.

With equal training at both origins the distance term of Equation 3 cancels and the size term remains. This is the same
decomposition for fine-tuned networks. The fits that alternated the origin of each target (repetition 0, fold 0) are
replayed and checked against the saved losses. For 64 training targets, the gradient of the score S at each origin is
multiplied with the training gradient of the loss l at each trained origin. One pass then adds about
    rate * clip / batch * mean over the trained origins u of < grad S(t), grad l(u) / (sqrt(v) + eps) >
to the optimism at origin t. `tfm25` does the same for the confirmation with random origins, where u runs over the nine
full hours from 16:00 to midnight.

    CUDA_VISIBLE_DEVICES=0 python -u size_term.py bolt        # or tfm25, t3, t0
"""

import gc
import os
import sys
import time

import gradients as G
import numpy as np
import torch
import turns

P, tr = G.P, G.tr
N, PART = 64, 1 << 25


def flat(g, params):
    """One bfloat16 vector. Its rounding (relative error below 0.4% per entry) averages out in a product, and one
    vector needs far fewer calls on a shared card than hundreds of tensors do."""
    return torch.cat([torch.zeros(p.numel(), dtype=torch.bfloat16, device=p.device) if v is None else v.reshape(-1).to(torch.bfloat16)
                      for v, p in zip(g, params, strict=True)])


def against(s, others, root):
    """Inner products of s / root with each of the other vectors, in parts to save memory."""
    out = torch.zeros(len(others), device=s.device)
    for c in range(0, len(s), PART):
        v = s[c : c + PART].float() / root[c : c + PART]
        for k, g in enumerate(others):
            out[k] += (v * g[c : c + PART].float()).sum()
    return out


def products(root, grad, losses, count, trained):
    """targets x score origins x trained origins. losses(i, u) gives (training loss, score) at origin u.
    The first and the last trained origin are the two compared ones."""
    out = torch.zeros(count, 2, len(trained), device=root.device)
    for i in range(count):
        loss, score = losses(i, trained[0])
        g0, s0 = grad(loss, True), grad(score, False)
        loss, score = losses(i, trained[-1])
        g1 = grad(loss, True)
        out[i, 0, [0, -1]] = against(s0, (g0, g1), root)
        if len(trained) == 2:  # not needed any more, and the large models have little memory to spare
            s0 = None
        s1 = grad(score, False)
        out[i, 1, [0, -1]] = against(s1, (g0, g1), root)
        for k, u in enumerate(trained[1:-1], 1):
            g = grad(losses(i, u)[0], False)
            out[i, 0, k], out[i, 1, k] = against(s0, (g,), root)[0], against(s1, (g,), root)[0]
        loss = score = g0 = g1 = s0 = s1 = g = None
    out = out.cpu().numpy()
    assert np.isfinite(out).all()
    return out


def moments(opt, params):
    """Scale of the Adam step per weight. Weights that the training loss never reaches have no moments and do not move."""
    done = next(s for s in map(opt.state.get, params) if s)["step"].item()
    root = [(s["exp_avg_sq"] / (1 - 0.999**done)).sqrt().float().reshape(-1) + 1e-8 if (s := opt.state.get(p))
            else torch.full((p.numel(),), torch.inf, device=p.device) for p in params]
    return torch.cat(root)


def replay(eng, net, params, opt, at, passes, measure, losses, clip):
    """Products, clipping factors and losses before the first pass and after those in `at`."""
    dots, cr, factor = [], [], []
    for ep in range(at[-1] + 1):
        if ep in at:
            net.eval()
            cr.append(losses())
            if ep:
                root = moments(opt, params)
                dots.append(measure(root))
                factor.append(clip(min(ep, at[-1] - 1)))
            if ep == 1:  # pretrained weights, scaled by the moments after the first pass
                keep = {k: v.cpu() for k, v in net.state_dict().items()}
                net.load_state_dict(eng.initial)
                dots.insert(0, measure(root))
                factor.insert(0, clip(0))
                net.load_state_dict(keep)
            root = None
            gc.collect()
        if ep < at[-1]:
            net.train()
            passes(ep)
    return np.stack(dots), np.array(factor), np.stack(cr)


def case(name, daily, eng, probe, src):
    """Replay of the first alternating fit of one model on one dataset."""
    tic = time.monotonic()
    x, sc, *_ = P.on_gpu(src)
    train, _, _, seed = tr.split(len(x), 0, 0)
    pick = np.random.default_rng(881208).permutation(np.flatnonzero(train))[:N]
    rows = G.batches(name, daily, x, train, seed, "alternate")
    eng.reset(seed)

    def pair(i, miss):
        one, scale = x[pick[i] : pick[i] + 1], float(sc[pick[i]])
        if name == "bolt":
            return probe.train_loss(one, miss), probe.score(one, miss, scale)
        h, y = probe.row(one, miss)
        q = probe.quantiles(h, miss)  # one forward pass for both
        sd = (h - torch.nanmean(h, 1, keepdim=True)).square().nanmean(1).sqrt().clamp_min(0.01)
        d = (y[:, :, None] - q.transpose(1, 2)) / sd[:, None, None]
        return 2 * torch.maximum(eng.tau * d, (eng.tau - 1) * d).mean(), tr.crps(q, y)[0] * 100 / scale

    def grad(loss, again):
        return flat(torch.autograd.grad(loss, probe.params, allow_unused=True, retain_graph=again and name != "bolt"), probe.params)

    def steps(ep):
        for b in rows[ep]:
            eng.batch.copy_(b)
            eng.graph.replay()

    dots, clip, cr = replay(
        eng, probe.net, probe.params, eng.opt, G.AT, steps,
        lambda root: products(root, grad, pair, len(pick), (probe.lag, 0)),
        lambda: G.losses(name, daily, eng, x, sc),
        lambda ep: probe.clip(rows[ep, :3]),
    )
    with np.load(G.fits(name, src) / f"{name}-{src}-0-0-alternate.npz") as f:
        off = np.abs(cr - f["cr"]).max() / f["cr"].mean()
        assert np.array_equal(f["train"], train)
    tr.save(G.OUT / f"size-{name}-{src}.npz", dots=dots, clip=clip, at=G.AT, cr=cr, train=train, pick=pick, drift=off)
    report(name, src, dots, off, tic)


def alternating(name, sources):
    for daily in (False, True):
        todo = [s for s in P.SOURCES if (s in P.DAILY) == daily and s in sources]
        todo = [s for s in todo if not (G.OUT / f"size-{name}-{s}.npz").exists()]
        if not todo:
            continue
        eng = G.engine(name, daily)
        if name != "bolt":  # single gradients in bfloat16 need less than gradients.py reserves (see run_gpu.sh)
            torch.cuda.set_per_process_memory_fraction(0.54 if name == "t3" else 0.34)
        probe = G.Probe(name, eng, daily)
        for src in todo:
            case(name, daily, eng, probe, src)
        del eng, probe
        torch.cuda.empty_cache()


def report(name, src, dots, off, tic):
    d = dots.mean((1, 3))  # mean over targets and trained origins
    print(name, src, "largest difference from the saved losses", f"{off:.1e}", "share at the later origin",
          np.round(d[:, 1] / d[:, 0], 2), round(time.monotonic() - tic, 1), "s", flush=True)
    turns.pause()


def planned(eng, C, D, src, arm):
    """Replay of the first fit of the confirmation for one dataset and training origin."""
    tic = time.monotonic()
    at = (0, *C.STAGES)
    x, sc, _, day = C.data(src)["train"]
    gx = torch.tensor(x, device="cuda")
    floor = torch.tensor(0.01 * sc, dtype=torch.float32, device="cuda")
    train, _ = C.split(day, D.groups(day - C.FIRST, 100), 0)
    seed = 100
    ids = D.order(np.flatnonzero(train), seed, max(C.STAGES), C.BATCH)
    miss = C.origins(ids.shape, seed, arm)
    pick = np.random.default_rng(881208).permutation(np.flatnonzero(train))[:N]
    trained = tuple(range(C.EARLY, C.LATE - 1, -1)) if arm == "random" else (C.EARLY, C.LATE)
    tau = torch.arange(1, 10, device="cuda")[None, :, None] / 10
    eng.reset(seed)

    def both(rows, m, low):
        """Training loss per row and forecasts at the origin m hours before midnight."""
        h = C.inputs(rows, m)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = eng.deciles(eng.net, h)
        lead = m[:, None] + torch.arange(C.H, device="cuda")
        q = q.gather(2, lead[:, None].expand(-1, 9, -1))
        d = (rows[:, None, C.END :] - q) / torch.maximum(h.std(1), low)[:, None, None]
        return 2 * torch.maximum(tau * d, (tau - 1) * d).mean((1, 2)), q

    def pair(i, u):
        k = pick[i]
        rows = gx[k : k + 1]
        loss, q = both(rows, torch.full((1,), u, device="cuda"), floor[k : k + 1])
        return loss[0], eng.crps(q, rows[:, C.END :])[0] * 100 / float(sc[k])

    def grad(loss, again):
        return flat(torch.autograd.grad(loss, eng.params, allow_unused=True, retain_graph=again), eng.params)

    def clip(ep):
        c = []
        for row, m in zip(ids[ep, :3], miss[ep, :3], strict=True):
            keep = row >= 0
            i, k = torch.as_tensor(row[keep], device="cuda"), torch.as_tensor(m[keep], device="cuda")
            total = None
            for part in torch.arange(len(i), device="cuda").split(32):
                g = grad(both(gx[i[part]], k[part], floor[i[part]])[0].sum() / len(i), False)
                total = g.float() if total is None else total + g.float()
            c.append(min(1.0, 1 / total.norm().item()))
        return float(np.mean(c))

    dots, factor, cr = replay(
        eng, eng.net, eng.params, eng.opt, at,
        lambda ep: eng.train(gx, floor, ids[ep], miss[ep]),
        lambda root: products(root, grad, pair, N, trained),
        lambda: eng.score(gx, sc, (C.EARLY, C.LATE)), clip,
    )
    with np.load(C.OUT / f"{src}-{arm}-0-0.npz") as f:
        off = np.abs(cr - f["cr"]).max() / f["cr"].mean()
        assert np.array_equal(f["train"], train)
    tr.save(G.OUT / f"size-tfm25-{src}-{arm}.npz", dots=dots, clip=factor, at=at, cr=cr, train=train, pick=pick, drift=off)
    report("tfm25", f"{src} {arm}", dots if arm == "random" else dots[..., :1], off, tic)


def confirmation():
    import confirm as C
    import design as D

    todo = [(s, arm) for s in C.FOLDER for arm in ("random", "early") if not (G.OUT / f"size-tfm25-{s}-{arm}.npz").exists()]
    if todo:
        eng = C.Engine()
        for src, arm in todo:
            planned(eng, C, D, src, arm)


if __name__ == "__main__":
    os.umask(0o077)
    name = sys.argv[1]
    if name == "tfm25":
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.cuda.set_per_process_memory_fraction(0.30)
        confirmation()
    else:
        if name == "bolt":
            tr.prepare()
            torch.cuda.set_per_process_memory_fraction(0.15)
        alternating(name, sys.argv[2:] or list(P.SOURCES))
    print("DONE", flush=True)
