"""Repartition identical observed examples for a frozen learner. Local GPU 0 only."""

import os
import time

import numpy as np
import torch
from event_transfer import BASE, DEST, score
from profile_events import SOURCES, dataset, summary


def grids(d, rng, ids, k):
    blocks = []
    for day in np.unique(d["i"][ids]):
        earlier = np.unique(d["i"][d["i"] < day])[-k:]
        assert len(earlier) == k
        pos = np.full((d["j"].max() + 1, k), -1)
        for t, date in enumerate(earlier):
            js = np.flatnonzero(d["i"] == date)
            pos[d["j"][js], t] = js
        pos = pos[(pos >= 0).all(1)]
        for i in ids[d["i"][ids] == day]:
            eligible = pos[d["g"][pos[:, 0]] != d["g"][i]]
            block = eligible[rng.choice(len(eligible), k, replace=False)][:, rng.permutation(k)]
            assert (d["i"][block] < day).all() and (d["g"][block] != d["g"][i]).all()
            blocks.append(block)
    return np.stack(blocks)


def pool_score(q, y, w):
    # q[case, group, horizon, level] is a set of weighted empirical distributions.
    vals = q.transpose(0, 2, 1, 3).reshape(len(q), 48, -1)
    weights = np.tile(w, q.shape[1]) / q.shape[1]
    ix = np.argsort(vals, axis=-1)
    a = np.take_along_axis(vals, ix, axis=-1)
    u = weights[ix]
    return 100 * ((np.abs(a - y[:, :, None]) - (2 * u.cumsum(-1) - u - 1) * a) * u).sum(2).mean(1)


def experiment(pipe, d):
    rng = np.random.default_rng(1281)
    levels = np.asarray(pipe.quantiles)
    weights = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])
    ids = np.flatnonzero(d["test"])
    lens = np.array([4 if len(np.unique(d["i"][d["i"] < day])) >= 4 else 2 for day in d["i"][ids]])
    preds = {}
    for k in np.unique(lens):
        ii = np.flatnonzero(lens == k)
        targets = ids[ii]
        b = grids(d, rng, targets, k)
        n = len(b)
        grid = np.arange(k * k).reshape(k, k)
        layouts = dict(
            unit=grid,
            date=grid.T,
            both=np.stack([np.roll(grid, t, axis=1).diagonal() for t in range(k)]),
        )
        for name in [*layouts, "random"]:
            if name == "random":
                perm = rng.permuted(np.broadcast_to(grid.ravel(), (n, k * k)), axis=-1).reshape(
                    n, k, k
                )
            else:
                perm = np.broadcast_to(layouts[name], (n, k, k))
            assert (np.sort(perm.reshape(n, -1), axis=1) == np.arange(k * k)).all()
            group = np.take_along_axis(b.reshape(n, -1), perm.reshape(n, -1), axis=1).reshape(
                n, k, k
            )
            if name in ("unit", "date", "both"):
                for key, long in [("i", name != "date"), ("j", name != "unit")]:
                    diff = np.diff(np.sort(d[key][group], axis=-1), axis=-1)
                    assert ((diff > 0) if long else (diff == 0)).all()
            cols = {key: [] for key in ["empirical", "single", "combined", "coverage"]}
            for begin in range(0, n, 24):
                ix = targets[begin : begin + 24]
                m = len(ix)
                donors = group[begin : begin + m]
                order = (d["dow"][ix, None] + np.arange(7)) % 7
                hist = np.take_along_axis(d["x"][donors], order[:, None, None, :, None], axis=3)
                current = np.take_along_axis(d["x"][ix], order[:, :, None], axis=1)
                ctx = np.concatenate(
                    [np.broadcast_to(current[:, None, None], (m, k, 1, 7, 48)), hist], axis=2
                )
                dy = d["y"][donors]
                fc = np.concatenate([np.full((m, k, 1, 48), np.nan), dy], axis=2)
                labels = d["y"][ix]
                g = torch.arange(m * k, device="cuda").repeat_interleave(k + 1)
                x = torch.as_tensor(ctx.reshape(-1, 336), dtype=torch.float32, device="cuda")
                f = torch.as_tensor(fc.reshape(-1, 48), dtype=torch.float32, device="cuda")
                z = pipe.model(
                    context=x, group_ids=g, num_output_patches=3, future_covariates=f
                ).quantile_preds
                q = z[:: k + 1].transpose(1, 2).float().cpu().numpy().reshape(m, k, 48, -1).clip(0)
                assert np.isfinite(q).all()
                cols["empirical"].append(
                    score(
                        dy.transpose(0, 1, 3, 2).reshape(m * k, 48, k), np.repeat(labels, k, axis=0)
                    )
                    .reshape(m, k)
                    .mean(1)
                )
                cols["single"].append(
                    score(q.reshape(m * k, 48, -1), np.repeat(labels, k, axis=0), weights)
                    .reshape(m, k)
                    .mean(1)
                )
                cols["combined"].append(pool_score(q, labels, weights))
                hit = (labels[:, None] >= q[:, :, :, np.argmin(abs(levels - 0.1))]) & (
                    labels[:, None] <= q[:, :, :, np.argmin(abs(levels - 0.9))]
                )
                cols["coverage"].append(hit.mean((1, 2)))
            for key, vals in cols.items():
                preds.setdefault(key + "_" + name, np.zeros(len(ids)))[ii] = np.concatenate(vals)
            print(k, name, round(float(np.mean(preds["single_" + name][ii])), 3), flush=True)
    table = summary(d, ids, {key: v for key, v in preds.items() if not key.startswith("coverage")})
    p = 1 / np.bincount(d["j"][ids])[d["j"][ids]]
    table["cover_single"] = table.model.map(
        lambda name: np.average(preds["coverage_" + name.split("_")[-1]], weights=p)
    ).where(table.model.str.startswith("single_"))
    table["four_examples"] = int((lens == 4).sum())
    return table


@torch.inference_mode()
def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    from chronos import Chronos3Pipeline

    torch.manual_seed(18031)
    torch.set_num_threads(1)
    pipe = Chronos3Pipeline.from_pretrained(str(BASE), device_map="cuda", dtype=torch.bfloat16)
    pipe.model.eval()
    t = time.monotonic()
    for src in SOURCES:
        print(src, flush=True)
        tab = experiment(pipe, dataset(src))
        print(
            tab[tab.reference.eq("single_random")].round(3).to_string(index=False),
            round(time.monotonic() - t, 1),
            flush=True,
        )
        tab.to_csv(DEST / (src + "_layout.csv"), index=False)


if __name__ == "__main__":
    run()
