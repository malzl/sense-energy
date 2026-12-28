"""Refit the original two-time comparisons, scoring each fitted model on all three sets."""

import argparse
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import refit_study
import torch
import vary_fold
from allocation import DEST, evaluate, get_views, network, single
from application import weights
from bolt_checks import default_fit, stopped_fit
from forward import forecast, later, ordered

ARMS = [
    "intensive",
    "default",
    "selected",
    "variable_alone",
    "repeat1",
    "repeat2",
    "repeat3",
    "undiluted",
]
SOURCES = ("sense", "uci")


def prep():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1") and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        10 * 1024**3 / torch.cuda.get_device_properties(0).total_memory
    )
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)


def get_train(src, arm, i, base, bank):
    raw, norm, site, group, day = base
    n = len(raw)
    seed = 840 + i
    torch.set_float32_matmul_precision("highest" if arm in ("default", "selected") else "high")
    folds = np.array_split(np.random.default_rng(411089).permutation(n), 5)
    test = np.isin(np.arange(n), folds[i])
    val = np.zeros_like(test)
    filename = DEST / f"grid_{src}_tiny_{seed}_70.npz"
    if arm in ("default", "selected"):
        with np.load(filename) as grid:
            for k, v in dict(site=site, group=group, day=day, train=~test).items():
                np.testing.assert_array_equal(grid[k], v)
            bit = grid["bit"].astype(int)
            common = (~grid["tagged"]) & ~test
        if arm == "selected":
            val[folds[(i + 1) % 5]] = True
        train = ~(test | val)
        idx = np.flatnonzero(train)
        chosen = np.random.default_rng([seed, 59677]).permutation(idx)[: round(0.4 * len(idx))]
        if arm == "default":
            np.testing.assert_equal(np.sort(chosen), np.flatnonzero(common))
        early = np.arange(2)[None, :] == bit[:, None]
        early[chosen] = True
        early = torch.as_tensor(early, device="cuda")
        views = get_views(raw, "issue")
        torch.manual_seed(seed + 40100)
        net = network("tiny")
        epoch = 0
        if arm == "selected":
            epoch, cr, _ = stopped_fit(net, views, norm, train, val, bit, early, seed, restore=True)
            np.testing.assert_allclose(evaluate(net, views, norm)["cr"], cr, rtol=0, atol=1.0e-7)
        else:
            assert 0.68 < default_fit(net, views, train, early, seed) < 0.72
            cr = evaluate(net, views, norm)["cr"]
        return net, cr, train, test, epoch, np.nan
    if arm in ("undiluted", "variable_alone"):
        filename = vary_fold.fname(src, seed, arm)
        net, d = vary_fold.train(src, seed, arm, raw, norm, bank, return_fit=True)
    else:
        study = None
        if arm.startswith("repeat"):
            rep = int(arm[-1])
            seed = 6300 + rep * 10 + i
            study = refit_study.spec(src, "repeat", rep, seed, i, 70)
            study.bit = np.load(study.register)
            filename = DEST / study.filename
            test = np.isin(np.arange(n), study.holdout)
        else:
            assert arm == "intensive"
        args = SimpleNamespace(
            mix=70,
            shared_weight=False,
            folds=True,
            forward=True,
            randomise=True,
            background=False,
            flip=False,
            rotate=False,
            percent=100,
            epochs=(1, 2, 4, 8, 16),
            batch=64,
            study=study,
            return_fit=True,
        )
        net, d = single(src, "tiny", seed, "issue", args)
    assert np.array_equal(d["train"], ~test)
    with np.load(filename) as ref:
        for k in ("train", "bit", "tagged"):
            np.testing.assert_equal(d[k], ref[k])
        diff = max(
            np.max(np.abs(d["cr_" + str(t)] - ref["cr_" + str(t)])) for t in (1, 2, 4, 8, 16)
        )
    return net, d["cr_16"], ~test, test, 16, diff


def run(src, arm, out):
    base = ordered(src)
    raw, norm, j, g, day = base
    _, u, scale, ug, ud = later(src)
    assert day.max() * 48 + 47 < ud.min() * 48 - 351
    bank = vary_fold.background(src, day) if arm in ("undiluted", "variable_alone") else None
    for i in range(5):
        fn = out / f"{src}_{arm}_{i}.npz"
        if fn.exists():
            continue
        net, cr, train, test, epoch, diff = get_train(src, arm, i, base, bank)
        assert not np.any(test & train)
        new = {}
        forecast(net, src, "issue", 16, new)
        f = new["future_cr_16"]
        assert np.isfinite(f).all() and f.shape == (len(u), 2)
        assert np.isfinite(cr).all() and cr.shape == (len(j), 2, 2)
        print("CHECK", src, arm, i, epoch, "max change", diff, "later mean", f.mean(0), flush=True)
        tmp = fn.with_suffix(".partial")
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, train=train, test=test, cr=cr, future=f, epoch=epoch, diff=diff)
        tmp.replace(fn)
        del net
        torch.cuda.empty_cache()
    print(summary(out, src, arm).to_string(index=False), flush=True)


def benefits(m, groups, days):
    assert len(m) == len(groups) == len(days)
    w = weights(groups, days, m)

    def fn(arr):
        return 100 * (1 - arr[..., 1] / arr[..., 0])

    a, b = m.mean(0)
    return [a, b, fn(m.mean(0)), *np.percentile(fn(w), [2.5, 97.5])]


def summary(out, src, arm):
    _, _, j, g, day = ordered(src)
    _, u, _, ug, ud = later(src)
    fs = []
    for i in range(5):
        with np.load(out / f"{src}_{arm}_{i}.npz") as raw:
            fs.append(dict(raw))
    s = np.stack([f["cr"] for f in fs])
    m, t = [np.stack([f[k] for f in fs]) for k in ("train", "test")]
    assert (
        (m.sum(0) == (3 if arm == "selected" else 4)).all()
        and (t.sum(0) == 1).all()
        and not (m & t).any()
    )
    train = (s * m[:, :, None, None]).sum(0) / m.sum(0)[:, None, None]
    held = (s * t[:, :, None, None]).sum(0)
    future = np.mean([f["future"] for f in fs], axis=0)
    d = dict(
        data=src,
        arm=arm,
        pairs=len(j),
        later_days=len(u),
        epochs="-".join(str(int(f["epoch"])) for f in fs),
    )
    for k, cr in [("train", train), ("held", held), ("later", future)]:
        units, days = (ug, ud) if k == "later" else (g.repeat(2), day.ravel())
        r = benefits(cr.reshape(-1, 2), units, days)
        d.update(
            {
                k + "_" + metric: val
                for metric, val in zip(("early", "late", "gain", "lo", "hi"), r, strict=True)
            }
        )
    d["gap"] = d["held_gain"] - d["train_gain"]
    d["sites_better"] = int(
        (pd.DataFrame(future[:, 0] - future[:, 1]).groupby(u).mean() > 0).sum().iloc[0]
    )
    d["max_prior_change"] = max(float(f["diff"]) for f in fs)
    if arm in ("default", "selected"):
        mode = "stop" if arm == "selected" else "default"
        ref = pd.read_csv(DEST / f"bolt_{src}_{mode}_scores.csv").query("setting==@arm").iloc[0]
        d["max_prior_change"] = max(
            abs(d[k + "_" + num] - ref[k + "_" + n])
            for k in ("train", "held")
            for num, n in [("early", "a"), ("late", "b")]
        )
    return pd.DataFrame([d])


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=SOURCES, required=True)
    ap.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    out = DEST / "later_scores"
    out.mkdir(exist_ok=True)
    if not a.summary:
        prep()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for arm in a.arms:
                run(a.source, arm, out)
        torch.cuda.synchronize()
    rows = pd.concat([summary(out, a.source, arm) for arm in a.arms])
    rows.to_csv(out / f"{a.source}_summary.csv", index=False)
