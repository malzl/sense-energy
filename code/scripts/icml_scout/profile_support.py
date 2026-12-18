"""Chronological contrasts conditional on an earlier holiday being available.

No individual results written to disk. A subprocess computes forest scores with
the local scikit-learn installation and passes arrays to the parent via a pipe.
"""

import contextlib
import hashlib
import io
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from event_transfer import BASE, DEST, ROOT, score
from profile_events import SOURCES, dataset, summary


def checksum(d):
    h = hashlib.sha256()
    for key in ["i", "j", "g", "dow", "test", "x", "y"]:
        x = np.ascontiguousarray(d[key], dtype="<f8")
        h.update(x.tobytes())
    return h.hexdigest()


def folds(d):
    return np.random.default_rng(591).permutation(d["g"].max() + 1)[d["g"]] % 4


def forest(src):
    from profile_forest import experiment
    from profile_weekday import trees

    d = dataset(src)
    ids = np.flatnonzero(d["test"])
    wd = dataset(src, weekdays_only=True)
    with contextlib.redirect_stdout(sys.stderr):
        predictions = experiment(d, 4, return_forecasts=True)
        loss = {"forest_" + name: score(val, d["y"][ids]) for name, val in predictions.items()}
        loss["masked_forest"] = score(trees(wd, ids), wd["y"][ids]) * wd["score_multiplier"][ids]
    package = io.BytesIO()
    np.savez(package, check=checksum(d), weekday=checksum(wd), **loss)
    sys.stdout.buffer.write(package.getvalue())


def choose(d, ids, seed):
    fold = folds(d)
    rng = np.random.default_rng(seed)
    match, random, shuffled, previous = [], [], [], []
    for i in ids:
        past = d["i"] < d["i"][i]
        same = np.flatnonzero(past & (d["j"] == d["j"][i]))
        previous.append(same[-1] if len(same) else -1)
        ix = np.flatnonzero(past & (fold != fold[i]))
        assert (d["g"][ix] != d["g"][i]).all()
        dist = ((d["profile"][ix] - d["profile"][i]) ** 2).mean(1)

        def take(seq):
            return seq[np.sort(np.unique(d["j"][seq], return_index=True)[1])[:4]]

        nearest = take(ix[dist.argsort()])
        match.append(nearest)
        random.append(take(rng.permutation(ix)))
        # Within each date, cyclically shift all eligible outcome labels by
        # a random non-zero offset after a random ordering. Re-use the mapping
        # within a query so that the four labels remain distinct.
        perm = nearest.copy()
        for day in np.unique(d["i"][nearest]):
            cells = rng.permutation(ix[d["i"][ix] == day])
            mapping = dict(zip(cells, np.roll(cells, rng.integers(1, len(cells))), strict=True))
            for k, row in enumerate(nearest):
                if row in mapping:
                    perm[k] = mapping[row]
        assert (d["i"][perm] == d["i"][nearest]).all() and (perm != nearest).all()
        shuffled.append(perm)
    return tuple(map(np.array, (match, random, shuffled, previous)))


def predict(pipe, d, ids, sel, labels=None, flag=False, masked=False):
    import torch

    if labels is None:
        labels = sel
    levels = np.asarray(pipe.quantiles)
    wt = np.diff(np.r_[0, (levels[1:] + levels[:-1]) / 2, 1])
    assert (d["i"][sel] < d["i"][ids, None]).all() and (d["i"][sel] == d["i"][labels]).all()
    q = []
    for lo in range(0, len(ids), 48):
        ix = ids[lo : lo + 48]
        pick = sel[lo : lo + 48]
        m = len(ix)
        order = (d["dow"][ix, None] + np.arange(7)) % 7
        aug = np.concatenate([ix[:, None], pick], 1)
        values = d["x"][aug]
        if masked:
            assert values.shape[2] == 5
            values = np.pad(values, ((0, 0), (0, 0), (0, 2), (0, 0)), constant_values=np.nan)
        x = np.take_along_axis(values, order[:, None, :, None], axis=2).reshape(m, len(aug[0]), 336)
        fc = np.concatenate([np.full((m, 1, 48), np.nan), d["y"][labels[lo : lo + 48]]], 1)
        if flag:
            x = np.concatenate([x, np.repeat(order >= 5, 48, 1)[:, None]], 1)
            fc = np.concatenate([fc, np.ones((m, 1, 48))], 1)
        n = x.shape[1]
        g = torch.arange(m, device="cuda").repeat_interleave(n)
        x = torch.as_tensor(x.reshape(-1, 336), dtype=torch.float32, device="cuda")
        f = torch.as_tensor(fc.reshape(-1, 48), dtype=torch.float32, device="cuda")
        z = pipe.model(
            context=x, group_ids=g, num_output_patches=3, future_covariates=f
        ).quantile_preds
        q.append(z[::n].float().cpu().numpy().transpose(0, 2, 1).clip(0))
    val = np.concatenate(q)
    assert np.isfinite(val).all()
    return np.sort(val, axis=2), wt


def run(pipe, src, proc):
    from event_transfer import mixture_gap

    d = dataset(src)
    wd = dataset(src, weekdays_only=True)
    ids = np.flatnonzero(d["test"])
    assert np.array_equal(ids, np.flatnonzero(wd["test"]))
    y = d["y"][ids]
    loss = {}
    coverage = {}
    levels = np.asarray(pipe.quantiles)

    def evaluate(name, rows, pick, masked=False, **kwargs):
        data = wd if masked else d
        q, w = predict(pipe, data, ids[rows], pick, masked=masked, **kwargs)
        q = q.astype(float) * data["score_multiplier"][ids[rows], None, None]
        loss[name] = np.full(len(ids), np.nan)
        loss[name][rows] = score(q, y[rows], w)
        left, right = [np.argmin(abs(levels - z)) for z in [0.1, 0.9]]
        coverage[name] = np.full(len(ids), np.nan)
        coverage[name][rows] = ((q[:, :, left] <= y[rows]) & (y[rows] <= q[:, :, right])).mean(1)
        print(src, name, round(float(np.nanmean(loss[name])), 3), flush=True)
        return q, w

    allrows = np.arange(len(ids))
    empty = np.empty((len(ids), 0), int)
    cal, w = evaluate("calendar", allrows, empty, flag=True)
    a, _, _, recent = choose(d, ids, 1401)
    sub = np.flatnonzero(recent >= 0)
    local = recent[sub, None]
    assert (d["j"][local[:, 0]] == d["j"][ids[sub]]).all()
    peer, _ = evaluate("matched", allrows, a)
    loss["equal"] = 0.5 * (loss["calendar"] + loss["matched"]) - 0.25 * mixture_gap(cal, peer, w)
    evaluate("calendar_matched", allrows, a, flag=True)
    own, _ = evaluate("previous", sub, local)
    evaluate("previous_calendar", sub, local, flag=True)
    evaluate("previous_matched", sub, np.column_stack([local, a[sub]]))
    loss["previous_equal"] = np.full(len(ids), np.nan)
    loss["previous_equal"][sub] = 0.5 * (
        loss["previous"][sub] + loss["matched"][sub]
    ) - 0.25 * mixture_gap(own, peer[sub], w)
    evaluate("masked_local", allrows, empty, masked=True)
    m, _, _, _ = choose(wd, ids, 1401)
    evaluate("masked_matched", allrows, m, masked=True)
    for seed in [1401, 1402, 1403, 1404]:
        match, r, s, _ = choose(d, ids, seed)
        assert np.array_equal(match, a)
        evaluate(f"shuffle_{seed}", allrows, a, labels=s)
        evaluate(f"random_{seed}", allrows, r)
        _, r, s, _ = choose(wd, ids, seed)
        evaluate(f"masked_shuffle_{seed}", allrows, m, labels=s, masked=True)
        evaluate(f"masked_random_{seed}", allrows, r, masked=True)
        if seed == 1401:
            evaluate("previous_random", sub, np.column_stack([local, choose(d, ids, seed)[1][sub]]))
    for label in ["random", "shuffle", "masked_random", "masked_shuffle"]:
        loss[label] = np.mean([loss[f"{label}_{j}"] for j in range(1401, 1405)], 0)
        coverage[label] = np.mean([coverage[f"{label}_{j}"] for j in range(1401, 1405)], 0)
    buf, _ = proc.communicate()
    assert proc.returncode == 0
    with np.load(io.BytesIO(buf)) as f:
        assert str(f["check"]) == checksum(d) and str(f["weekday"]) == checksum(wd)
        loss.update({k: f[k] for k in f if k not in ("check", "weekday")})
    for key, rows in [("all", allrows), ("prior", sub)]:
        losses = {
            name: v[rows]
            for name, v in loss.items()
            if not (key == "all" and name.startswith("previous"))
        }
        assert np.isfinite(list(losses.values())).all()
        tab = summary(d, ids[rows], losses)
        j = d["j"][ids[rows]]
        weights = 1 / np.bincount(j)[j]
        tab["coverage"] = tab.model.map(
            {k: np.average(v[rows], weights=weights) for k, v in coverage.items()}
        )
        tab.to_csv(DEST / (src + "_support_" + key + ".csv"), index=False)
        print(
            src, key, tab[tab.reference.eq("calendar")].round(4).to_string(index=False), flush=True
        )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--forest":
        forest(sys.argv[2])
        return
    import torch
    from chronos import Chronos3Pipeline

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    torch.manual_seed(18031)
    torch.set_num_threads(1)
    pipe = Chronos3Pipeline.from_pretrained(str(BASE), device_map="cuda", dtype=torch.bfloat16)
    pipe.model.eval()
    t = time.monotonic()
    with torch.inference_mode():
        for src in sys.argv[1:] or SOURCES:
            print(src, round(time.monotonic() - t, 1), flush=True)
            with subprocess.Popen(
                [str(ROOT / ".venv/bin/python"), "-B", str(Path(__file__)), "--forest", src],
                stdout=subprocess.PIPE,
            ) as proc:
                run(pipe, src, proc)
    print("seconds", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    main()
