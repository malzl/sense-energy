"""Weekday-only comparison. Keep all the original dates and cases at evaluation."""

import sys
import time

import numpy as np
from event_transfer import BASE, DEST, score
from profile_events import SOURCES, dataset, summary


def trees(d, ids):
    from profile_forest import sample

    x = d["x"]
    work = d["work"]
    t = np.arange(48) * np.pi / 24
    avg = (work + np.roll(work, 1, 1) + np.roll(work, -1, 1)) / 3
    shift = np.roll(work, 1, 1) - np.roll(work, -1, 1)
    f = [
        work,
        avg,
        shift,
        np.sin(t),
        np.cos(t),
        work.std(1)[:, None],
        d["rough"][:, None],
        x.std(1),
        x.min(1),
        x.max(1),
        *x.transpose(1, 0, 2),
    ]
    X = np.stack(np.broadcast_arrays(*f), axis=-1).astype("float32")
    rng = np.random.default_rng(591)
    fold = rng.permutation(np.unique(d["g"]).max() + 1)[d["g"]] % 4
    n = 96
    out = np.full((len(ids), 48, n), np.nan)
    for day in np.unique(d["i"][ids]):
        for group in range(4):
            q = np.flatnonzero((d["i"][ids] == day) & (fold[ids] == group))
            if len(q) == 0:
                continue
            train = np.flatnonzero((d["i"] < day) & (fold != group))
            assert not np.intersect1d(d["g"][ids[q]], d["g"][train]).size
            a = sample(
                X[train].reshape(-1, X.shape[-1]),
                d["y"][train].ravel(),
                X[ids[q]].reshape(-1, X.shape[-1]),
                rng,
            )
            out[q] = a.reshape(len(q), 48, n)
    assert np.isfinite(out).all()
    return out


def predict(pipe, d, ids, picks):
    import torch

    # Rotate Mon-Fri, so each week ends with the most recent observed working day.
    # Drop both weekend slots and the corresponding covariate positions.
    x = d["x"]
    weight = np.diff(
        np.r_[0, (np.asarray(pipe.quantiles)[:-1] + np.asarray(pipe.quantiles)[1:]) / 2, 1]
    )
    q = []
    for lo in range(0, len(ids), 48):
        ix = ids[lo : lo + 48]
        sel = picks[lo : lo + 48]
        n = 1 + sel.shape[1]
        aug = np.concatenate([ix[:, None], sel], 1)
        order = (d["dow"][ix, None] + np.arange(5)) % 5
        a = np.take_along_axis(x[aug], order[:, None, :, None], axis=2)
        future = np.concatenate([np.full((len(ix), 1, 48), np.nan), d["y"][sel]], axis=1)
        groups = torch.arange(len(ix), device="cuda").repeat_interleave(n)
        x0 = torch.as_tensor(a.reshape(-1, 240), dtype=torch.float32, device="cuda")
        f = torch.as_tensor(future.reshape(-1, 48), dtype=torch.float32, device="cuda")
        with torch.inference_mode():
            z = pipe.model(
                context=x0, group_ids=groups, num_output_patches=3, future_covariates=f
            ).quantile_preds
        q.append(z[::n].float().cpu().numpy().transpose(0, 2, 1).clip(0))
    return np.concatenate(q), weight


def test(d, pipe):
    ids = np.flatnonzero(d["test"])
    week = d["work"]
    rng = np.random.default_rng(308)
    selections = {s: [] for s in ("matched", "random", "unit", "mixed")}
    y = d["y"][ids]
    loss = {}
    if pipe is None:
        loss["tree"] = score(trees(d, ids), y)
    else:
        for i in ids:
            earlier = np.flatnonzero((d["i"] < d["i"][i]) & (d["g"] != d["g"][i]))
            distance = np.mean((d["profile"][earlier] - d["profile"][i]) ** 2, 1)
            matched = earlier[np.argsort(distance)]
            random = rng.permutation(earlier)
            k = 4
            for name, seq in [("matched", matched), ("random", random)]:
                hit = np.sort(np.unique(d["j"][seq], return_index=True)[1])[:k]
                selections[name].append(seq[hit])
            different = []
            for j in matched:
                if d["i"][j] in d["i"][different] or d["j"][j] in d["j"][different]:
                    continue
                different.append(j)
                if len(different) == k:
                    break
            for j in matched:
                if len(different) == k:
                    break
                if d["j"][j] not in d["j"][different]:
                    different.append(j)
            selections["mixed"].append(different)
            same = matched[d["j"][matched] == d["j"][matched[0]]]
            # If fewer than four dates are available, supplement from the next closest unit.
            selections["unit"].append(
                np.r_[same, matched[d["j"][matched] != d["j"][matched[0]]]][:k]
            )
        for method, choices in [("local", np.empty((len(ids), 0), int)), *selections.items()]:
            pick = np.array(choices)
            assert (
                np.all(d["i"][pick] < d["i"][ids, None])
                and not (d["g"][pick] == d["g"][ids, None]).any()
            )
            pred, wt = predict(pipe, d, ids, pick)
            loss[method] = score(pred, y, wt)
            if pick.shape[1]:
                loss["empirical_" + method] = score(d["y"][pick].transpose(0, 2, 1), y)
                raw = d["y"][pick] - week[pick] + week[ids, None, :]
                loss["shift_" + method] = score(np.maximum(0, raw.transpose(0, 2, 1)), y)
            print(method, flush=True)
    loss["persistence"] = score(d["x"][ids].transpose(0, 2, 1), y)
    reported = {m: v * d["score_multiplier"][ids] for m, v in loss.items()}
    tab = summary(d, ids, reported)
    tab["weekday_scale_crps"] = tab.model.map(
        dict(
            zip(
                loss,
                np.average(
                    np.stack(list(loss.values())),
                    axis=1,
                    weights=1 / np.bincount(d["j"][ids])[d["j"][ids]],
                ),
                strict=True,
            )
        )
    )
    return tab


if __name__ == "__main__":
    pipe = None
    tag = "forest"
    if "--gpu" in sys.argv:
        import os

        import torch
        from chronos import Chronos3Pipeline

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        torch.manual_seed(18031)
        torch.set_num_threads(1)
        pipe = Chronos3Pipeline.from_pretrained(str(BASE), device_map="cuda", dtype=torch.bfloat16)
        pipe.model.eval()
        tag = "base"
    t = time.monotonic()
    for src in SOURCES:
        print(src, flush=True)
        d = dataset(src, weekdays_only=True)
        tab = test(d, pipe)
        print(
            tab[tab.reference.eq("persistence")].round(3).to_string(index=False),
            round(time.monotonic() - t, 1),
            flush=True,
        )
        tab.to_csv(DEST / (src + "_weekday_" + tag + ".csv"), index=False)
