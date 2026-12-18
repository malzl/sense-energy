"""One aligned example of a previous event versus continuous labelled history.

Every method uses data from the same 365-day window (shorter at the start
of the Seattle records). No earlier data are used for computing the scale
of a prior event. All available cases are kept and the fallback is explicit.
"""

import os
import time

import numpy as np
from event_transfer import BASE, DEST, panel, score
from profile_events import SOURCES, dataset, summary
from profile_support import folds, predict


def memory(d, ids):
    fold = folds(d)
    members = {s: [] for s in ["own", "peer", "recent", "nearest"]}
    counts = []
    for i in ids:
        prior = (d["i"] < d["i"][i]) & (d["i"] - 7 >= d["i"][i] - 365)
        outside = np.flatnonzero(prior & (fold != fold[i]))
        own = np.flatnonzero(prior & (d["j"] == d["j"][i]))
        counts.append(len(own))
        assert len(outside) > 0 and (d["g"][outside] != d["g"][i]).all()
        members["peer"].append(outside)
        if len(own):
            ds = ((d["profile"][own] - d["profile"][i]) ** 2).mean(1)
            members["recent"].append(own[-1:])
            members["nearest"].append(own[ds.argmin() : ds.argmin() + 1])
            members["own"].append(own)
        else:
            for name in ("own", "recent", "nearest"):
                members[name].append(outside)
    data = {**d}
    indexes = {}
    for name, groups in members.items():
        indexes[name] = len(data["i"]) + np.arange(len(ids))
        for key in ["x", "y"]:
            data[key] = np.concatenate([data[key], np.array([d[key][s].mean(0) for s in groups])])
        data["i"] = np.r_[data["i"], [d["i"][s].max() for s in groups]]
    assert (data["i"][indexes["own"]] < d["i"][ids]).all()
    return data, indexes, np.array(counts)


def continuous(pipe, src, d, ids):
    import torch

    _, y, _, flag = panel(src)
    pred = np.full((len(ids), 48, len(pipe.quantiles)), np.nan, dtype=np.float32)
    width = np.minimum(365, d["i"][ids])
    for days in np.unique(width):
        rows = np.flatnonzero(width == days)
        for start in range(0, len(rows), 8):
            b = rows[start : start + 8]
            i = ids[b]
            pos = d["i"][i, None] + np.arange(-days, 0)
            x = y[pos, d["j"][i, None]]
            assert (pos.max(1) == d["i"][i] - 1).all()
            x = x / np.nanmean(x[:, -7:], (1, 2), keepdims=True)
            ctx = np.stack([x.reshape(len(i), -1), np.repeat(flag[pos], 48, 1)], 1)
            fc = np.broadcast_to(np.array([np.nan, 1])[None, :, None], (len(i), 2, 48)).copy()
            c = torch.as_tensor(ctx.reshape(len(i) * 2, -1), device="cuda", dtype=torch.float32)
            f = torch.as_tensor(fc.reshape(len(i) * 2, 48), device="cuda", dtype=torch.float32)
            g = torch.arange(len(i), device="cuda").repeat_interleave(2)
            v = pipe.model(
                context=c, group_ids=g, num_output_patches=3, future_covariates=f
            ).quantile_preds
            pred[b] = v[::2].float().cpu().numpy().transpose(0, 2, 1).clip(0)
    assert np.isfinite(pred).all()
    return np.sort(pred, axis=2), width


def trial(pipe, src):
    from event_transfer import mixture_gap

    d = dataset(src)
    ids = np.flatnonzero(d["test"])
    data, ix, n = memory(d, ids)
    y = d["y"][ids]
    loss = {}
    cover = {}
    lev = np.asarray(pipe.quantiles)
    wt = np.diff(np.r_[0, (lev[:-1] + lev[1:]) / 2, 1])
    lower, upper = [np.argmin(abs(lev - p)) for p in (0.1, 0.9)]

    def record(name, q):
        loss[name] = score(q, y, wt)
        cover[name] = ((q[:, :, lower] <= y) & (q[:, :, upper] >= y)).mean(1)
        print(src, name, round(loss[name].mean(), 4), flush=True)

    preds = {}
    for name, keys, flag in [
        ("calendar", [], True),
        ("peer", ["peer"], False),
        ("recent", ["recent"], False),
        ("nearest", ["nearest"], False),
        ("own", ["own"], False),
        ("own_calendar", ["own"], True),
        ("both", ["own", "peer"], False),
    ]:
        picks = np.stack([ix[s] for s in keys], 1) if keys else np.empty((len(ids), 0), int)
        pred, w = predict(pipe, data, ids, picks, flag=flag)
        np.testing.assert_array_equal(w, wt)
        record(name, pred)
        if name in ("own", "peer"):
            preds[name] = pred
    loss["equal"] = 0.5 * (loss["own"] + loss["peer"]) - 0.25 * mixture_gap(
        preds["own"], preds["peer"], wt
    )
    reference, width = continuous(pipe, src, d, ids)
    record("continuous", reference)
    support = np.flatnonzero(n > 0)
    for name, rows in [("all", np.arange(len(n))), ("prior", support)]:
        tab = summary(d, ids[rows], {k: v[rows] for k, v in loss.items()})
        j = d["j"][ids[rows]]
        weights = 1 / np.bincount(j)[j]
        tab["coverage"] = tab.model.map(
            {k: np.average(v[rows], weights=weights) for k, v in cover.items()}
        )
        tab["mean_events"] = np.average(n[rows], weights=weights)
        tab["mean_days"] = np.average(width[rows], weights=weights)
        tab["fallback_cases"] = int((n[rows] == 0).sum())
        tab.to_csv(DEST / (src + "_memory_" + name + ".csv"), index=False)
        print(tab[tab.reference.eq("continuous")].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    import torch
    from chronos import Chronos3Pipeline

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.manual_seed(18031)
    torch.set_num_threads(1)
    pipe = Chronos3Pipeline.from_pretrained(str(BASE), device_map="cuda", dtype=torch.bfloat16)
    pipe.model.eval()
    t = time.monotonic()
    with torch.inference_mode():
        for src in SOURCES:
            trial(pipe, src)
            print(src, round(time.monotonic() - t, 1), flush=True)
