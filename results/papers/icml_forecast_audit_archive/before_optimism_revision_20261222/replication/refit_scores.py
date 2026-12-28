"""Evaluate the recorded predictions and measure variation over fits."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from bridge import matrix, predict, same, relative, summarise
from refit_study import DEST, PANELS, PASSES, ROOT, spec, plan, verify


def load(file):
    with np.load(DEST / file) as f:
        return {
            k: f[k]
            for k in (
                "day",
                "site",
                "group",
                "bit",
                "train",
                "tagged",
                "share",
                *(f"cr_{e}" for e in PASSES),
            )
        }


def checked(src, args):
    task, k, seed, fold, pct = args
    s = spec(src, *args)
    d = load(s.filename)
    np.testing.assert_array_equal(d["bit"], np.load(s.register))
    keep = np.ones(s.n, dtype=bool)
    if fold is not None:
        keep[s.holdout] = False
    np.testing.assert_array_equal(d["train"], keep)
    assert d["share"] == pct
    tag = keep.copy()
    kept = np.where(keep)[0]
    tag[
        kept[
            np.random.default_rng([seed, 59677]).permutation(len(kept))[
                : round((2 * pct / 100 - 1) * len(kept))
            ]
        ]
    ] = False
    np.testing.assert_array_equal(d["tagged"], tag)
    return d


def pooled(base, fits, e):
    assert len(fits) == 5
    for d in fits:
        same(base, d)
    mask = np.stack([d["train"] for d in fits])
    assert (mask.sum(0) == 4).all()
    y = np.stack([d[f"cr_{e}"] for d in fits]).astype(float)
    assert y.shape == (5, len(base["bit"]), 2, 2) and (y >= 0).all() and np.isfinite(y).all()
    r = np.sum(y * mask[:, :, None, None], axis=0) / 4
    w = np.sum(y * ~mask[:, :, None, None], axis=0)
    return np.concatenate([r, w], axis=-1).reshape(-1, 4)


def cells(d, e):
    return matrix(d[f"cr_{e}"], d["bit"]).astype(float).mean(0)


def history(src, root):
    pred = json.loads((root / "history_prediction.json").read_text())["predictions"][src]
    anchor = checked(src, next(plan("base")))
    fits = {s: [checked(src, args) for args in plan("history") if args[-1] == s] for s in (50, 70)}
    for a, b in zip(fits[50], fits[70]):
        same(a, b, ("bit", "site", "group", "train", "day"))
    for e in PASSES:
        ref = cells(anchor, e)
        raw = {s: pooled(anchor, fits[s], e) for s in (50, 70)}
        for s in (50, 70):
            r = summarise(anchor, src, e, s, ref, raw)
            r.update(zip(("aa", "ab", "ba", "bb"), ref))
            if s == 70:
                f = pred[str(e)]
                r.update(
                    recorded=f["P70"],
                    recorded_g=f["g"],
                    recorded_v=f["V70"],
                    recorded_b=f["V50"],
                    difference_from_record=r["shift"] - f["P70"],
                    recorded_error=r["distortion"] - f["P70"],
                    recorded_change_error=r["change"] - f["P70"],
                )
            yield r


def predictions(src):
    base = load(f"grid_{src}_tiny_718_50.npz")
    fits = [("original", 0, 718, base)]
    for args in plan("seeds"):
        t, k, seed, fold, share = args
        d = checked(src, args)
        same(base, d, ("site", "group", "day", "train", "tagged"))
        assert np.array_equal(base["bit"], d["bit"]) == (t == "fixed")
        fits.append((t, k, seed, d))
    for label, k, seed, d in fits:
        for e in PASSES:
            c = cells(d, e)
            for s in (10, 30, 50, 70, 90):
                p = predict(c, s)
                yield dict(
                    data=src,
                    condition=label,
                    rep=k,
                    seed=seed,
                    epoch=e,
                    share=s,
                    aa=c[0],
                    ab=c[1],
                    ba=c[2],
                    bb=c[3],
                    g=p["g"],
                    balanced=p["balanced"],
                    predicted=p["predicted"],
                    shift=p["shift"],
                )


def refits(src):
    base = load(f"grid_{src}_tiny_718_50.npz")
    for k in range(4):
        if k == 0:
            fits = [load(f"grid_{src}_tiny_{i}_70.npz") for i in range(840, 845)]
        else:
            fits = [checked(src, a) for a in plan("repeat") if a[1] == k]
        for e in PASSES:
            a, b, c, d = pooled(base, fits, e).mean(0)
            r, w = relative(a, b), relative(c, d)
            yield dict(data=src, rep=k, epoch=e, reused=r, withheld=w, distortion=w - r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--sources", nargs="+", choices=PANELS, default=PANELS)
    p.add_argument(
        "--stages",
        nargs="+",
        choices=["history", "seeds", "repeat"],
        default=["history", "seeds", "repeat"],
    )
    args = p.parse_args()
    verify(args.root)
    for stage in args.stages:
        rows = []
        for src in args.sources:
            if stage == "history":
                rows.extend(history(src, args.root))
            if stage == "seeds":
                rows.extend(predictions(src))
            if stage == "repeat":
                rows.extend(refits(src))
        df = pd.DataFrame(rows)
        f = DEST / f"study_{stage}.csv"
        df.to_csv(f, index=False)
        print(f.name)
        print(
            df[(df.epoch == 16) & (df.share == 70 if "share" in df else True)][
                [
                    v
                    for v in (
                        "data",
                        "condition",
                        "rep",
                        "g",
                        "shift",
                        "predicted",
                        "reused",
                        "withheld",
                        "distortion",
                        "change",
                        "error",
                        "change_error",
                        "error14_lo",
                        "error14_hi",
                    )
                    if v in df
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
