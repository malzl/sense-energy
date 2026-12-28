"""An incumbent forecast and the AutoGluon origin sampler on disjoint episodes."""

import argparse
import copy
import os
import numpy as np
import pandas as pd
import torch
from allocation import DEST, evaluate, get_views, network
from forward import ordered, later, forecast
from later_scores import prep, benefits
from application import weights

SOURCES = ("uci",)
ARMS = ("incumbent", "native", "all_leads")


def indices(n, seed, steps=1000):
    # AutoGluon 1.6.1 ChronosFineTuningDataset, prediction_length=63.
    from gluonts.transform import ExpectedNumInstanceSampler

    origins = ExpectedNumInstanceSampler(num_instances=1.0, min_future=63, min_instances=1)
    rng = torch.Generator()
    np.random.seed(seed)
    buf = []
    out = []
    j = 0
    x = np.zeros(399, dtype="f")
    while len(out) < steps * 32:
        for i in origins(x):
            buf.append((j % n, i))
            if len(buf) >= 10000:
                out.append(buf.pop(int(torch.randint(10000, size=(), generator=rng))))
        j += 1
    return np.array(out[: steps * 32]).T


def samples(raw, train, seed, arm):
    v = raw[train].reshape(-1, 399)
    series, origin = indices(len(v), seed)
    assert origin.min() >= 0 and origin.max() <= 336 and len(np.unique(series)) == len(v)
    if arm != "native":
        origin[:] = 336
    c = np.arange(-336, 0) + origin[:, None]
    x = v[series[:, None], np.maximum(0, c)]
    x[c < 0] = np.nan
    y = v[series[:, None], np.arange(63) + origin[:, None]]
    if arm == "incumbent":
        y[:, :15] = np.nan
    y = np.pad(y, ((0, 0), (0, 1)), constant_values=np.nan)
    return (
        torch.tensor(x, device="cuda"),
        torch.tensor(y, device="cuda"),
        np.arange(len(x)).reshape(-1, 32),
        series,
        origin,
    )


def fit(net, views, norm, val, inputs):
    ctx, target, ids, series, origin = inputs
    rates = torch.arange(1000, 0, -1, device="cuda", dtype=torch.float32) * 1e-8
    rate = rates[0].clone()
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=0.0, fused=True, capturable=True
    )
    validation = []

    def assess(i):
        nonlocal best, at, checkpoint
        with torch.no_grad():
            metric = evaluate(net, views, norm)["cr"][val].mean()
        assert np.isfinite(metric)
        validation.append(metric)
        if metric < best:
            best, at, checkpoint = metric, i, copy.deepcopy(net.state_dict())
        net.train()

    best, at, checkpoint = np.inf, 0, None
    assess(0)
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
            if (i + 1) % 100 == 0:
                assess(i + 1)
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.isfinite(loss)
    assert max(state["step"].item() for state in opt.state.values()) == 1000
    net.load_state_dict(checkpoint)
    assert len(validation) == 11 and at == 100 * np.argmin(validation)
    np.testing.assert_allclose(
        evaluate(net, views, norm)["cr"][val].mean(), best, rtol=0, atol=1e-7
    )
    return (
        at,
        np.array(validation),
        np.sum(origin[: at * 32] == 336),
        len(np.unique(series[: at * 32][origin[: at * 32] == 336])),
    )


def summary(src, arm, d, fs):
    _, _, j, g, day = d
    _, u, _, ug, ud = later(src)
    m = np.stack([r["train"] for r in fs])
    t = np.stack([r["test"] for r in fs])
    assert (m.sum(0) == 3).all() and (t.sum(0) == 1).all() and not (m & t).any()
    v = np.stack([r["cr"] for r in fs])
    train = (v * m[:, :, None, None]).sum(0).reshape(-1, 2) / 3
    held = (v * t[:, :, None, None]).sum(0).reshape(-1, 2)
    future = np.mean([r["future"] for r in fs], axis=0)
    z = dict(
        data=src,
        arm=arm,
        steps="-".join(str(int(r["at"])) for r in fs),
        n_at_336=sum(int(r["n336"]) for r in fs),
        unique=sum(int(r["unique"]) for r in fs),
        total=sum(int(r["at"]) * 32 for r in fs),
    )
    for k, cr in [("train", train), ("held", held), ("later", future)]:
        units, days = (ug, ud) if k == "later" else (g.repeat(2), day.ravel())
        z.update(
            {
                k + "_" + field: val
                for field, val in zip(
                    ("a", "b", "gain", "lo", "hi"), benefits(cr, units, days), strict=True
                )
            }
        )
    w = weights(g.repeat(2), day.ravel(), np.c_[train, held])
    z["gap"] = z["held_gain"] - z["train_gain"]
    z["lo"], z["hi"] = np.percentile(100 * (w[:, 1] / w[:, 0] - w[:, 3] / w[:, 2]), [2.5, 97.5])
    return z


def comparisons(src, out):
    """Match the two training schedules by record, fold and evaluation date."""
    _, _, _, g, day = ordered(src)
    _, _, _, ug, ud = later(src)
    inputs = []
    for arm in ("incumbent", "native"):
        fs = []
        for i in range(5):
            with np.load(out / f"{src}_{arm}_{i}.npz") as raw:
                fs.append(dict(raw))
        m, t, cr = (np.stack([f[k] for f in fs]) for k in ("train", "test", "cr"))
        if inputs:
            np.testing.assert_array_equal(m, base[0])
            np.testing.assert_array_equal(t, base[1])
        base = m, t
        tr = (cr * m[:, :, None, None]).sum(0).reshape(-1, 2) / 3
        ho = (cr * t[:, :, None, None]).sum(0).reshape(-1, 2)
        future = np.mean([f["future"] for f in fs], axis=0)
        inputs.append((np.c_[tr, ho], future))
    a, b = inputs
    x = np.c_[a[0], b[0]]

    def gap(z):
        return 100 * (z[..., 1] / z[..., 0] - z[..., 3] / z[..., 2])

    def delta(z):
        return gap(z[..., :4]) - gap(z[..., 4:])

    w = weights(g.repeat(2), day.ravel(), x)
    row = dict(data=src, change=delta(x.mean(0)))
    row["lo"], row["hi"] = np.percentile(delta(w), [2.5, 97.5])

    def gain(x):
        avg = x.mean(0)
        return 100 * (1 - avg[1] / avg[0])

    for key, v, unit, stat in (
        ("train", x[:, :2], g.repeat(2), gain),
        ("gap", x[:, :4], g.repeat(2), lambda z: gap(z.mean(0))),
        ("change", x, g.repeat(2), lambda z: delta(z.mean(0))),
        ("later", a[1], ug, gain),
    ):
        vals = [stat(v[unit != group]) for group in np.unique(unit)]
        row[key + "_min"], row[key + "_max"] = min(vals), max(vals)
    return row


def run(src):
    out = DEST / "origins"
    out.mkdir(exist_ok=True)
    raw, norm, j, g, day = d = ordered(src)
    assert day.max() * 48 + 47 < later(src)[-1].min() * 48 - 351
    folds = np.array_split(np.random.default_rng(411089).permutation(len(j)), 5)
    views = get_views(raw, "issue")
    for arm in ARMS:
        fs = []
        for i in range(5):
            fn = out / f"{src}_{arm}_{i}.npz"
            if not fn.exists():
                test = np.isin(np.arange(len(j)), folds[i])
                val = np.isin(np.arange(len(j)), folds[(i + 1) % 5])
                train = ~(test | val)
                seed = 840 + i
                inputs = samples(raw, train, seed, arm)
                torch.manual_seed(seed + 40100)
                net = network("tiny")
                at, trace, n336, uniq = fit(net, views, norm, val, inputs)
                cr = evaluate(net, views, norm)["cr"]
                buf = {}
                forecast(net, src, "issue", 16, buf)
                future = buf["future_cr_16"]
                assert np.isfinite(future).all() and np.isfinite(cr).all()
                with fn.with_suffix(".tmp").open("wb") as file:
                    np.savez_compressed(
                        file,
                        train=train,
                        test=test,
                        cr=cr,
                        future=future,
                        at=at,
                        trace=trace,
                        n336=n336,
                        unique=uniq,
                    )
                fn.with_suffix(".tmp").replace(fn)
                del inputs, net
                torch.cuda.empty_cache()
            with np.load(fn) as rawfile:
                fs.append(dict(rawfile))
            print(src, arm, i, fs[-1]["at"], fs[-1]["trace"].round(3), flush=True)
        df = pd.DataFrame([summary(src, arm, d, fs)])
        df.to_csv(out / f"{src}_{arm}.csv", index=False)
        print(df.to_string(index=False), flush=True)

    pd.DataFrame([comparisons(src, out)]).to_csv(out / f"{src}_contrast.csv", index=False)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=SOURCES, required=True)
    args = ap.parse_args()
    prep()
    torch.set_float32_matmul_precision("highest")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(args.source)
    torch.cuda.synchronize()
