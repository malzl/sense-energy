"""Chronological model selection using only the original training period.

Run from the root, one task per invocation. Splits are common across series.
The validation windows use the histories available at each individual origin.
Only the separate evaluation script loads the test arrays.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TASKS = (
    "nhs",
    "electricity",
    "redset",
    "fev_entsoe_15T",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
    "fev_redset_15T",
    "fev_redset_1H",
)
FAMILIES = ("nested", "separate", "value", "squared")
WIDTHS = (24, 48)
FLOORS = (0.01, 0.1)
EPOCHS = (5, 15, 30)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = (413, 103, 1709)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("stage", choices=("prepare", "train", "select", "refit"))
    parser.add_argument("--loss", choices=FAMILIES)
    parser.add_argument("--width", type=int, choices=WIDTHS)
    parser.add_argument("--floor", type=float, choices=FLOORS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    os.environ["SPANS_SLOTS"] = str(
        np.load(ROOT / "local" / args.task / "train/y.npy", mmap_mode="r").shape[1]
    )

import torch
from data import LOCAL, OUT, load
from fit import build_targets
from peak_spans import STEP, B, H, Nested, Net, T, gap, recover
from score import K, policy
from torch import nn


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def folder(task):
    p = LOCAL / task / ("selection_t2" if task in ("electricity", "redset") else "selection")
    p.mkdir(exist_ok=True)
    return p


def fit_indices(task, meta):
    """Last complete date known at the first test origin.

    Half-hourly public panels use information through t-2. The NHS sample
    already has a month between periods. Native task training ends at or
    before the first official origin.
    """
    day = meta.day.to_numpy()
    if task in ("electricity", "redset"):
        first_test = {"electricity": 731, "redset": 60}[task]
        assert day.max() == first_test - 1
        return np.flatnonzero(day <= first_test - 2)
    return np.arange(len(meta))


def split(task):
    meta = pd.read_csv(LOCAL / task / "train/index.csv")
    dates = np.unique(meta.day)
    start = dates[4 * len(dates) // 5]
    train = np.flatnonzero(meta.day.to_numpy() < start - 1)
    eligible = fit_indices(task, meta)
    valid = eligible[meta.day.to_numpy()[eligible] >= start]
    assert len(train) and len(valid) and meta.day[train].max() + 2 <= meta.day[valid].min()
    return meta, train, valid


def values(y):
    # Each entry is normalised by action capacity. Shapes are n x B x number of starts.
    result = {}
    for k in K:
        g = gap(y, k)
        if y.ndim == 3:
            # Accumulate band increments exactly as in the trajectory experiment.
            increments = np.stack([np.clip(g / STEP - i, 0, 1).mean(1) for i in range(B)], axis=1)
            result[k] = increments.cumsum(1) / np.arange(1, B + 1)[None, :, None]
        else:
            result[k] = np.minimum(g[:, None, :] / (STEP * np.arange(1, B + 1)[None, :, None]), 1)
    return result


def prepare(task):
    meta, train, valid = split(task)
    hist = load(task, "train", "daily")[valid]
    alt = load(task, "train", "alt")[valid]
    true = load(task, "train", "y")[valid]
    assert hist.shape == alt.shape == (len(valid), 28, T)
    cached = {}
    for name, y in (("h", hist), ("a", alt), ("y", true)):
        for k, v in values(y).items():
            cached[name + str(k)] = v
    np.savez(folder(task) / "validation.npz", **cached)
    print(
        task, "fit / gap / validation", len(train), len(meta) - len(train) - len(valid), len(valid)
    )


def encoder(loss, width, channels):
    net = (Nested if loss == "nested" else Net)(channels)
    if width != 48:
        net.encoder = nn.Sequential(
            nn.Conv1d(channels, width, 1),
            nn.SiLU(),
            *[
                z
                for d in (1, 2, 4)
                for z in (nn.Conv1d(width, width, 5, padding=2 * d, dilation=d), nn.SiLU())
            ],
        )
        net.mix = nn.Sequential(nn.Conv1d(2 * width, width, 1), nn.SiLU())
        net.head = nn.Conv1d(width, B * H, 1)
        net.other = nn.Linear(width, B)
    return net


def prediction(net, x, loss):
    net.eval()
    with torch.inference_mode():

        def infer(z):
            if loss == "nested":
                return net.distribution(z, True)
            if loss == "separate":
                return net(z).exp()
            return net(z, True)

        p = torch.cat([infer(batch) for batch in x.split(256)]).numpy()
    assert np.isfinite(p).all()
    if loss in ("nested", "separate"):
        assert np.allclose(p.sum(-1), 1.0, atol=2e-5)
        return {k: recover(p, k) for k in K}, p
    return {k: p.reshape(-1, B, H, T)[:, :, k - 1, : T - k + 1].astype(float) for k in K}, None


def mix(h, v, w):
    if w == 0:
        return h
    return {k: (1 - w) * h[k] + w * v[k] for k in K}


def measure(meta, h, v, y, weight):
    use = policy(mix(h, v, weight), y)["nine"]
    return pd.Series(use).groupby(meta.j.to_numpy()).mean().mean()


def saved(task):
    with np.load(folder(task) / "validation.npz") as vals:
        return [{k: vals[a + str(k)] for k in K} for a in ("h", "a", "y")]


def train_model(task, loss, width, floor, seed, final=None):
    torch.manual_seed(seed)
    meta, tr, va = split(task)
    x = load(task, "train", "x")
    targets = load(task, "train", "label")
    if final is None:
        h, alt, y = saved(task)
        xv = torch.from_numpy(x[va])
        x, targets = x[tr], targets[tr]
    elif task in ("electricity", "redset"):
        ix = fit_indices(task, meta)
        x, targets = x[ix], targets[ix]
    x = torch.from_numpy(x)
    mean = x.mean((0, 2), keepdims=True)
    sd = x.std((0, 2), keepdims=True).clamp(min=floor)
    x = ((x - mean) / sd).clamp(-6, 6)
    if final is None:
        xv = ((xv - mean) / sd).clamp(-6, 6)
    labels = build_targets(targets, "value" if loss == "squared" else loss)
    net = encoder(loss, width, x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS[-1], eta_min=0.0004)
    rows = []
    for epoch in range(1, 1 + (EPOCHS[-1] if final is None else final)):
        net.train()
        for ii in torch.randperm(len(x)).split(256):
            z, truth = x[ii], labels[ii]
            if loss == "nested":
                logz, scores = net.distribution(z, False)
                obj = (logz - (truth * scores).sum((1, 2))).mean() / B
            elif loss == "separate":
                obj = -(truth * net(z)).sum(2).mean()
            elif loss == "value":
                obj = nn.functional.binary_cross_entropy_with_logits(net(z, "logits"), truth)
            else:
                obj = nn.functional.mse_loss(net(z, True), truth)
            assert torch.isfinite(obj)
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        scheduler.step()
        if final is None and epoch in EPOCHS:
            v, _ = prediction(net, xv, loss)
            for w in WEIGHTS:
                rows.append(
                    dict(
                        task=task,
                        loss=loss,
                        width=width,
                        floor=floor,
                        seed=seed,
                        epoch=epoch,
                        weight=w,
                        use=measure(meta.iloc[va], h, v, y, w),
                    )
                )
    if final is None:
        path = folder(task) / f"val_{loss}_{width}_{floor}_{seed}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
    else:
        torch.save(
            dict(
                net=net.state_dict(),
                mu=mean,
                sd=sd,
                loss=loss,
                width=width,
                seed=seed,
                epoch=final,
                floor=floor,
                n=len(x),
            ),
            folder(task) / f"refit_{loss}_{seed}.pt",
        )


def choose(task):
    from itertools import product

    files = [
        folder(task) / f"val_{loss}_{width}_{floor}_{seed}.csv"
        for loss, width, floor, seed in product(FAMILIES, WIDTHS, FLOORS, SEEDS)
    ]
    d = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
    keys = ["loss", "width", "floor", "epoch", "weight"]
    assert d.task.eq(task).all() and not d.duplicated(keys + ["seed"]).any()
    assert len(d) == len(files) * len(EPOCHS) * len(WEIGHTS)
    avg = d.groupby(keys, as_index=False).use.mean()
    assert np.ptp(avg.query("weight==0").use) < 1e-10
    meta, tr, va = split(task)
    h, a, y = saved(task)
    selected = []
    for name, losses in (
        ("nested", ["nested"]),
        ("separate", ["separate"]),
        ("direct", ["squared", "value"]),
    ):
        # Maximum mean benefit per series. Break ties by lower learned weight,
        # fewer epochs, fewer channels, larger SD floor and finally loss name.
        b = (
            avg[avg.loss.isin(losses)]
            .sort_values(
                ["use", "weight", "epoch", "width", "floor", "loss"],
                ascending=[False, True, True, True, False, True],
            )
            .iloc[0]
            .to_dict()
        )
        selected.append(dict(method=name, **b))
    for w in WEIGHTS:
        d.loc[len(d)] = [task, "alternative", 0, 0.0, 0, 0, w, measure(meta.iloc[va], h, a, y, w)]
    best = (
        d[d.loss == "alternative"].sort_values(["use", "weight"], ascending=[False, True]).iloc[0]
    )
    selected.append(
        dict(
            method="alternative",
            loss="alternative",
            width=0,
            floor=0.0,
            epoch=0,
            weight=best.weight,
            use=best.use,
        )
    )
    s = pd.DataFrame(selected)
    s["task"] = task
    s["training"] = len(tr)
    s["embargo"] = len(fit_indices(task, meta)) - len(va) - len(tr)
    s["refit"] = len(fit_indices(task, meta))
    s["before_test_gap"] = len(meta) - len(fit_indices(task, meta))
    s["validation"] = len(va)
    s["dates"] = meta.iloc[va].day.nunique()
    s["series"] = meta.iloc[va].j.nunique()
    s["first"] = meta.iloc[va].day.min()
    d.to_csv(OUT / f"validation_grid_{task}.csv", index=False)
    s.to_csv(OUT / f"validation_choice_{task}.csv", index=False)
    print(s.to_string(index=False), flush=True)


def refit(task, loss, seed):
    choice = pd.read_csv(OUT / f"validation_choice_{task}.csv")
    sel = choice[choice.loss == loss]
    if sel.empty:
        return
    row = sel.iloc[0]
    if task in ("electricity", "redset"):
        assert row.before_test_gap > 0
    train_model(task, loss, int(row.width), float(row.floor), seed, int(row.epoch))


if __name__ == "__main__":
    configure()
    if args.stage == "prepare":
        prepare(args.task)
    if args.stage == "train":
        assert None not in [args.loss, args.width, args.floor, args.seed]
        train_model(args.task, args.loss, args.width, args.floor, args.seed)
    if args.stage == "select":
        choose(args.task)
    if args.stage == "refit":
        refit(args.task, args.loss, args.seed)
