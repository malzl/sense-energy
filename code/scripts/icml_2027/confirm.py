"""Run one fixed retrospective analysis. Persist aggregate tables only."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from contrast import DOSES, SEEDS, clean, fit, summarize
from experiments import OUT, member_crps, panel, valid
from exposure import network
from origins import diagnose, score
from split import PUBLIC, public_digest
from trials import make

HERE = Path(__file__).parent
RECORD = OUT / "evaluation"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_table(frame, name, path):
    assert not frame.empty
    frame.to_csv(path / (name + ".csv"), index=False, float_format="%.12g")


def runplan(task):
    seed, data, smoke = task
    net = network(2)
    return fit(net, data, seed, doses=(1,) if smoke else DOSES)


def frozen(net, x, scale):
    out = []
    for i in range(0, len(x), 1024):
        b = torch.tensor(x[i : i + 1024], dtype=torch.float32)
        out.append(score(net, b, scale[i : i + len(b)], [0, 15]))
    return np.concatenate(out)


def scheduled(source, data, smoke, folder):
    doses = (1,) if smoke else DOSES
    seeds = (SEEDS[0],) if smoke else SEEDS
    take = data["train"]
    hold = data["transfer"]
    subset = take | hold
    assert (not (take & hold).any()) and take.any()
    if hold.any():
        assert not set(data["groups"][take]) & set(data["groups"][hold])
    compact = {k: data[k][subset] for k in ("x", "prior", "scale", "train", "transfer")}
    with ProcessPoolExecutor(max_workers=len(seeds), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(runplan, (s, compact, smoke)) for s in seeds]
        net = network(2)
        original = frozen(net, data["x"], data["scale"])
        pieces = [
            clean(data, k, original[k], tag)
            for k, tag in [(np.ones(len(take), bool), "all_frozen"), (take, "trial_frozen")]
        ]
        print(source, "frozen", len(take), flush=True)
        s = [p.result() for p in jobs]
    trial, held = zip(*s, strict=True)
    byseed = [summarize(data, z, seed, doses) for z, seed in zip(trial, seeds, strict=True)]
    average = summarize(data, np.mean(trial, axis=0), "mean", doses)
    write_table(pd.concat([average, *byseed]), source + "_contrast", folder)
    if hold.any():
        pieces.append(clean(data, hold, original[hold], "transfer_frozen"))
        pieces.append(clean(data, hold, np.mean(held, axis=0), "transfer_adapted"))
        pieces.append(
            clean(
                data, hold, original[hold] - np.mean(held, axis=0), "transfer_frozen_minus_adapted"
            )
        )
    write_table(pd.concat(pieces), source + "_reference", folder)
    checks = []
    for z, seed in zip(trial, seeds, strict=True):
        for d, r in zip(doses, z, strict=True):
            checks.append(diagnose(original[take], r).assign(seed=seed, dose=d))
    write_table(pd.concat(checks), source + "_diagnostics", folder)
    row = {
        "source": source,
        "hash": data["hash"],
        "rows": len(take),
        "grid": int(data["grid"].sum()),
        "intervention": int(take.sum()),
        "external": int(hold.sum()),
        "groups": len(set(data["groups"])),
        "sites": len(set(data["series"])),
        "trial_sites": len(set(data["series"][take])),
        "seeds": list(seeds),
        "doses": list(doses),
    }
    return row


@torch.inference_mode()
def regional(source, folder):
    dates, y, g, active, first = panel(source, True)
    h = y.shape[-1]
    gap = 15 if h == 48 else 8
    start = dates.get_loc(first)
    scale = np.nanmean(y[: start - 1], axis=(0, 2))
    t, j = np.where(
        np.stack([valid(a, active) for a in y.transpose(1, 0, 2)], axis=1)
        & (np.arange(len(y))[:, None] >= start)
    )
    net = network(2)
    net.eval()
    values = y.transpose(1, 0, 2).reshape(len(g), -1)
    ptr = h * t
    target = values[j[:, None], ptr[:, None] + np.arange(h)]
    assert np.isfinite(target).all()
    results = []
    for lag in (gap, 0):
        x = values[j[:, None], ptr[:, None] + np.arange(-336 - gap, -lag)]
        q = (
            torch.cat(
                [
                    net(context=b).quantile_preds[:, :, lag : lag + h]
                    for b in torch.tensor(x, dtype=torch.float32).split(64)
                ]
            )
            .numpy()
            .astype(float)
        )
        assert np.isfinite(q).all()
        w = np.repeat(q, [3, 2, 2, 2, 2, 2, 2, 2, 3], axis=1)
        cr = member_crps(w, target).mean(1) / scale[j]
        results.append(
            np.column_stack(
                [
                    cr,
                    abs(q[:, 4] - target).mean(1) / scale[j],
                    ((target >= q[:, 0]) & (target <= q[:, 8])).mean(1),
                    (q[:, -1] - q[:, 0]).mean(1) / scale[j],
                ]
            )
        )
    data = dict(day=t, series=j, groups=g[j])
    r = clean(data, np.ones(len(j), bool), np.stack(results, axis=1), "all_frozen")
    write_table(r, source.split("/")[0] + "_reference", folder)
    return dict(
        source=source,
        schedule=public_digest(),
        rows=len(t),
        grid=int((len(dates) - start) * len(g)),
        sites=len(g),
    )


def smoke_data():
    rng = np.random.default_rng(550)
    ids = np.repeat(np.arange(6), 12)
    return dict(
        series=ids,
        groups=ids,
        day=np.tile(np.arange(12) * 28, 6),
        scale=np.ones(len(ids)),
        x=rng.normal(size=(len(ids), 399)),
        prior=rng.normal(size=(len(ids), 399)),
        train=ids < 4,
        transfer=ids >= 4,
        grid=np.ones(len(ids), bool),
        hash="synthetic",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["sense", "noaa", "uci", "regional", "synthetic"])
    args = parser.parse_args()
    src = args.source
    smoke = src == "synthetic"
    path = OUT / "smoke" if smoke else RECORD
    path.mkdir(exist_ok=True, parents=True)
    entry = path / (src + ".json")
    if not smoke and (entry.exists() or any(path.glob(src + "_*.csv"))):
        raise SystemExit("Previous aggregate record exists for this source")
    if src == "regional":
        records = [regional(s, path) for s in PUBLIC]
    else:
        data = smoke_data() if smoke else make(src, True)
        records = [scheduled(src, data, smoke, path)]
    names = [s.split("/")[0] for s in PUBLIC] if src == "regional" else [src]
    artifacts = {p.name: digest(p) for key in names for p in path.glob(key + "_*.csv")}
    scripts = [
        "confirm",
        "contrast",
        "trials",
        "experiments",
        "exposure",
        "origins",
        "raw_sense",
        "noaa",
        "uci",
        "split",
    ]
    src_hash = {k: digest(HERE / (k + ".py")) for k in scripts}
    root = HERE.parents[2]
    for name in ["ANALYSIS_PLAN.md", "TEST_LOCK.md"]:
        if not smoke:
            src_hash[name] = digest(root / name)
    entry.write_text(
        json.dumps(
            dict(records=records, inputs=src_hash, outputs=artifacts), indent=2, sort_keys=True
        )
        + "\n"
    )
    print(records, flush=True)


if __name__ == "__main__":
    main()
