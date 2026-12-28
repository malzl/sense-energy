"""Blind decoding of assigned forecast representations with unaltered histories and labels."""

import argparse
import os
import time

import numpy as np
import torch
from inputs import DEST, REGISTERS
from models import network
from pairs import pair


def metrics(pred, truth, norm):
    weights = np.array([0.15] + [0.1] * 7 + [0.15])
    center = 2 * weights.cumsum() - 1 - weights
    # pair, two dates, two calls, target, decile
    a = pred.astype(float)
    obs = truth[:, :, None, :, None].astype(float)
    diff = obs - a
    ordered = np.sort(a, axis=-1)
    cr = (((obs - ordered).__abs__() - ordered * center) * weights).sum(-1)
    ma = abs(diff[..., 4])
    pin = (2 * np.maximum(np.arange(1, 10) * 0.1 * diff, (np.arange(1, 10) * 0.1 - 1) * diff)).mean(
        -1
    )
    sc = 100 / norm[:, None, None]
    return dict(
        cr=cr.mean(-1) * sc,
        ma=ma.mean(-1) * sc,
        pin=pin.mean(-1) * sc,
        width=(ordered[..., 8] - ordered[..., 0]).mean(-1) * sc,
        spread=(ordered * center * weights).sum(-1).mean(-1) * sc,
        med=abs(a[:, :, :, :, 4] - obs[..., 0]).mean(-1) * sc,
        cvr=((obs[..., 0] >= ordered[..., 0]) & (obs[..., 0] <= ordered[..., 8])).mean(-1),
    )


def get_views(raw, design):
    z = torch.tensor(raw, device="cuda")
    if design == "scale":
        mean = z.reshape(len(z), 2, 133, 3).mean(-1)
        return mean[:, :, :112], mean[:, :, :112].repeat_interleave(3, -1), mean[:, :, 117:], (5, 3)
    if design == "history":
        return z[:, :, 240:336], z[:, :, :336], z[:, :, 351:], (15, 1)
    if design == "issue":
        return z[:, :, :336], z[:, :, :351], z[:, :, 351:], (15, 0)
    if design == "identity":
        return z[:, :, :336], z[:, :, :336], z[:, :, 351:], (15, 1)
    raise ValueError(design)


def readout(net, x, meta, h, k):
    g, r = meta
    if not k:
        r = 1
    if r == 0:
        g, r = 0, 1
    q = net(context=x).quantile_preds
    q = q[:, :, g * r : (g + h) * r].float().transpose(1, 2)
    if r > 1:
        q = q.unflatten(1, (h, r)).mean(2)
    return q


@torch.inference_mode()
def evaluate(net, views, norm):
    net.eval()
    a, b, y, meta = views
    out = []
    for k, x in enumerate([a, b]):
        pred = []
        for vals in x.flatten(0, 1).split(256):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = readout(net, vals, meta, y.shape[2], k)
            pred.append(q)
        out.append(torch.cat(pred).unflatten(0, (len(x), 2)).cpu().numpy())
    return metrics(np.stack(out, 2), y.cpu().numpy(), norm)


def single(source, size, seed, design, args):
    t = time.monotonic()
    mix = getattr(args, "mix", None)
    equal = getattr(args, "shared_weight", False)
    study = getattr(args, "study", None)
    if study is not None:
        assert mix in (50, 70) and design in ("history", "issue")
        assert equal == (design == "history") and args.forward and args.randomise
        assert not (args.background or args.rotate or args.flip)
        args.skew = "early" if mix == 70 else None
    elif mix is not None:
        assert (
            (args.folds or (mix == 50 and seed == 718))
            and args.forward
            and args.randomise
            and design == "issue"
            and not args.background
        )
        args.skew = "early" if mix > 50 else ("late" if mix < 50 else None)
    if equal:
        assert (
            (not args.forward or study is not None)
            and design in ("history", "issue")
            and not args.rotate
            and not args.background
        )

    if args.forward:
        from forward import forecast, ordered

        raw, norm, j, g, day = ordered(source)
    else:
        raw, norm, j, g, day = pair(source)
    n = len(j)
    # The seeded control uses 0 to assign the earlier date to A and the later date to B.
    bit = np.random.default_rng([seed, 81231]).integers(0, 2, n)
    suffix = ""
    if args.randomise:
        # A register is generated once and kept separate from optimisation seeds.
        suffix = "_random"
        token = study.bit if study is not None else np.load(REGISTERS / f"register_{source}_{size}_{seed}_{design}.npy")
        assert token.shape == (n,) and set(token) == {0, 1}
        bit = token.astype(int)
    if args.flip:
        bit = 1 - bit
        suffix += "_opp"
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng([seed, 40268]).permutation(n)[: round(0.8 * n)]] = True
    if args.forward:
        mask[:] = True
        suffix += "_future"
        if args.folds and study is not None:
            mask[study.holdout] = False
        elif args.folds:
            assert (
                840 <= seed < 845
                and design == "issue"
                and (args.skew == "early" or mix is not None)
            )
            folds = np.array_split(np.random.default_rng(411089).permutation(n), 5)
            mask[folds[seed - 840]] = False
            suffix += "_folds"
    a, b, y, meta = views = get_views(raw, design)
    h = y.shape[-1]
    sub = np.flatnonzero(mask)
    assigned = bit.copy()
    tagged = mask.copy()
    if args.percent < 100:
        suffix += f"_tag{args.percent}"
        tagged[:] = False
        tagged[
            np.random.default_rng([seed, 5381]).permutation(sub)[
                : round(len(sub) * args.percent / 100)
            ]
        ] = True
        assigned[~tagged] = np.random.default_rng([seed, 4571]).integers(0, 2, n)[~tagged]
    sel = (sub, assigned[sub])
    rev = (sub, 1 - assigned[sub])
    z = torch.cat([a[sel], b[rev], y[sel], y[rev]], -1)
    if equal:
        suffix += "_shared"
    if args.skew:
        # Assign the common task to a random subset of pairs, leaving the rest balanced.
        assert args.forward and not args.rotate and (design == "issue" or study is not None) and args.randomise
        suffix += "_" + args.skew
        common = np.random.default_rng([seed, 59677]).permutation(len(z))[
            : round((0.8 if mix is None else abs(2 * mix - 100) / 100) * len(z))
        ]
        tagged[sub[common]] = False
        newpart = b[sel][:, 336:]
        z = torch.cat(
            [z, newpart, torch.tensor(~tagged[sub], device="cuda", dtype=z.dtype)[:, None]], 1
        )
    if args.rotate:
        assert not args.flip and args.percent == 100
        suffix += "_rotated"
        alternate = torch.cat([a[rev], b[sel], y[rev], y[sel]], -1)
    if args.background:
        from sampling import read

        assert design == "scale" and source != "noaa" and not args.rotate
        suffix += "_mixed"
        store = read(source)
        bank = store["x"][:, : store["ends"][0] - 336]
        # Sample only complete earlier 399-step windows with replacement.
        bad = np.pad((~np.isfinite(bank)).cumsum(1), ((0, 0), (1, 0)))
        js, offs = np.where(bad[:, 399:] == bad[:, :-399])
        past = torch.as_tensor(bank, device="cuda")
        background_rng = np.random.default_rng([seed, 9812])
    torch.manual_seed(seed + 40100)
    net = network(size)
    rng = np.random.default_rng([seed, 4977])
    opt = torch.optim.AdamW(net.parameters(), lr=1.0e-4, fused=True, capturable=True)
    bs = args.batch
    taus = torch.arange(1, 10, device="cuda")[None, None, :] / 10
    batch = torch.zeros(bs, z.shape[1], device="cuda")
    use = torch.ones(bs, device="cuda")
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        ca, cb, ya, yb = batch[:, : a.shape[-1] + b.shape[-1] + 2 * h].split(
            [a.shape[-1], b.shape[-1], h, h], 1
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qa = readout(net, ca, meta, h, 0)
            qb = readout(net, cb, meta, h, 1)
            if args.skew == "early":
                short = cb[:, -96:] if design == "history" else cb[:, :336]
                alt = readout(net, short, meta, h, 0)
                qb = torch.where(batch[:, -1:, None].bool(), alt, qb)
            elif args.skew == "late":
                alt = readout(net, torch.cat([ca, batch[:, -16:-1]], 1), meta, h, 1)
                qa = torch.where(batch[:, -1:, None].bool(), alt, qa)

            def loss(q, target, c):
                scale = c.std(-1, correction=0).clamp(min=1e-4)
                d = target[:, :, None] - q
                return 2 * torch.maximum(taus * d, (taus - 1) * d).mean((-1, -2)) / scale

            if equal:
                # The common history is the intersection of the paths available to both tasks.
                common_a, common_b = (ca, cb[:, -96:]) if design == "history" else (ca, cb[:, :336])
                la, lb = loss(qa, ya, common_a), loss(qb, yb, common_b)
            else:
                la = loss(qa, ya, ca)
                lb = loss(qb, yb, cb)
            if args.skew == "early" and not equal:
                lb = torch.where(batch[:, -1].bool(), loss(qb, yb, cb[:, :336]), lb)
            elif args.skew == "late":
                la = torch.where(
                    batch[:, -1].bool(), loss(qa, ya, torch.cat([ca, batch[:, -16:-1]], 1)), la
                )
            objective = ((la + lb) * use).sum() / use.sum()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    data = dict(bit=bit, train=mask, tagged=tagged, site=j, group=g, day=day)
    stem = "future" if args.forward else "alloc"
    fn = DEST / f"{stem}_{source}_{size}_{seed}_{design}{suffix}.npz"
    if mix is not None:
        fn = DEST / f"grid_{source}_{size}_{seed}_{mix}.npz"
        data["share"] = np.array(mix)
        if study is not None:
            fn = DEST / study.filename
    i = 0
    elapsed = 0.0
    for epoch in range(max(args.epochs) + 1):
        if epoch:
            if mix is not None:
                torch.cuda.synchronize()
                start_train = time.monotonic()
            net.train()
            epoch_data = alternate if args.rotate and epoch % 2 == 0 else z
            if args.background:
                indices = background_rng.integers(len(js), size=(len(z) * 9, 2))
                v = past[
                    torch.tensor(js[indices], device="cuda")[:, :, None],
                    torch.tensor(offs[indices], device="cuda")[:, :, None]
                    + torch.arange(399, device="cuda"),
                ]
                v = v.unflatten(-1, (133, 3)).mean(-1)
                back = torch.cat(
                    [
                        v[:, 0, :112],
                        v[:, 1, :112].repeat_interleave(3, -1),
                        v[:, 0, 117:],
                        v[:, 1, 117:],
                    ],
                    -1,
                )
                epoch_data = torch.cat([z, back])
            for u in epoch_data[
                torch.as_tensor(rng.permutation(len(epoch_data)), device="cuda")
            ].split(bs):
                if len(u) < bs:
                    batch[len(u) :].copy_(epoch_data[: bs - len(u)])
                batch[: len(u)].copy_(u)
                use[: len(u)].fill_(1)
                use[len(u) :].fill_(0)
                if i < 4:
                    step()
                else:
                    if i == 4:
                        with torch.cuda.graph(graph):
                            step()
                    graph.replay()
                i += 1
            if mix is not None:
                torch.cuda.synchronize()
                elapsed += time.monotonic() - start_train
        if epoch not in args.epochs:
            continue
        if mix is not None:
            data[f"seconds_{epoch}"] = elapsed
        scores = evaluate(net, views, norm)
        data.update({f"{label}_{epoch}": w for label, w in scores.items()})
        cr = scores["cr"]
        match = (cr[:, 0, 0] + cr[:, 1, 1]) / 2
        cross = (cr[:, 0, 1] + cr[:, 1, 0]) / 2
        flag = (cross - match) * (1 - 2 * bit)
        point = np.stack([cr[sel], cr[rev]])
        summary = [
            (flag[tagged] > 0).mean() if tagged.any() else "unassigned",
            (flag[~mask] > 0).mean() if (~mask).any() else "chronological",
            point[0, :, 0].mean(),
            point[0, :, 1].mean(),
            point[1, :, 0].mean(),
            point[1, :, 1].mean(),
            *(
                forecast(net, source, design, epoch, data)
                if args.forward and mix is None
                else (cr[~mask].mean((0, 1)) if (~mask).any() else ())
            ),
        ]
        print(
            source,
            size,
            design,
            seed,
            epoch,
            round(time.monotonic() - t, 1),
            [round(v, 4) if not isinstance(v, str) else v for v in summary],
            flush=True,
        )
        assert np.isfinite(cr).all()
        if getattr(args, "return_fit", False):
            if epoch == max(args.epochs):
                assert all(v["step"].item() == i for v in opt.state.values())
                return net, data
        else:
            np.savez(fn, **data)
    assert all(v["step"].item() == i for v in opt.state.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", choices=["uci", "noaa"], default=["uci", "noaa"])
    parser.add_argument("--models", nargs="+", default=["tiny"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[342])
    parser.add_argument("--design", nargs="+", default=["scale", "history", "issue"])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--randomise", action="store_true")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--folds", action="store_true")
    parser.add_argument("--mix", type=int, choices=[10, 30, 50, 70, 90])
    parser.add_argument("--shared-weight", action="store_true")
    parser.add_argument("--skew", choices=["early", "late"])
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--epochs", type=int, nargs="+", default=[0, 1, 4, 16, 32, 64])
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if (args.forward or args.background) and args.sources != ["uci"]:
        parser.error("Use --sources uci for chronological or background runs")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(
        7.0 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for seed in args.seeds:
            for size in args.models:
                for design in args.design:
                    for source in args.sources:
                        single(source, size, seed, design, args)
