"""Check one balanced fit against matched refits. All saved tables contain group summaries."""

import argparse
import numpy as np
import pandas as pd
from analyse import DEST, scores
from application import weights
from diagnosis import matrix

SHARES = (10, 30, 50, 70, 90)
PASSES = (1, 2, 4, 8, 16)
FOLDS = range(840, 845)


def read(stem):
    with np.load(DEST / (stem + ".npz")) as f:
        return dict(f)


def same(a, b, keys=("site", "group", "day")):
    for key in keys:
        np.testing.assert_array_equal(a[key], b[key])


def relative(a, b):
    return 100 * (1 - b / a)


def predict(cells, share):
    aa, ab, ba, bb = cells
    early, midnight = (aa + ba) / 2, (ab + bb) / 2
    g = ((ab - aa) + (ba - bb)) / 2
    delta = 2 * share / 100 - 1
    e, m = early - delta * (ba - aa) / 2, midnight + delta * (ab - bb) / 2
    np.testing.assert_allclose(e - m, early - midnight - delta * g, atol=1e-10)
    fitted = relative(e, m)
    return dict(
        g=g,
        balanced=relative(early, midnight),
        predicted=fitted,
        shift=relative(early, midnight) - fitted,
        linear=100 * delta * g / early,
        score_shift=delta * g,
        early=early,
        midnight=midnight,
    )


def summarise(d, src, epoch, share, ref, z):
    # Use the actual date of each forecast for the calendar weights.
    # Refits are averaged within each training status by date.
    cells = matrix(d[f"cr_{epoch}"], d["bit"]).astype(float)
    np.testing.assert_allclose(cells.mean(0), ref, atol=1e-9)

    def outcomes(c, y, b):
        p = predict(c, share)
        r, w = relative(*y[:2]), relative(*y[2:])
        dist = w - r
        change = dist - (relative(*b[2:]) - relative(*b[:2]))
        return dict(
            **p,
            reused=r,
            withheld=w,
            distortion=dist,
            error=dist - p["shift"],
            change=change,
            change_error=change - p["shift"],
            reused_error=r - p["predicted"],
            score_distortion=(y[2] - y[3]) - (y[0] - y[1]),
        )

    a, b = z[share], z[50]
    obs = outcomes(ref, a.mean(0), b.mean(0))
    row = dict(data=src, epoch=epoch, share=share, n=len(cells), **obs)
    g, day = np.repeat(d["group"], 2), d["day"].ravel()
    for block in (14, 28):
        # Each date contributes to a single assignment group; use separate
        # denominators for its mean losses to preserve equal assignment weights.
        is_a = (d["bit"][:, None] == np.arange(2)).ravel()
        values = d[f"cr_{epoch}"].reshape(-1, 2).astype(float)
        mat = np.column_stack(
            (is_a, ~is_a, values * is_a[:, None], values * (~is_a[:, None]), a, b)
        )
        sums = weights(g, day, mat, block=block)
        den = sums[:, :2].sum(1, keepdims=True)
        boot = outcomes(
            (sums[:, 2:6] / np.repeat(sums[:, :2], 2, axis=1)).T,
            (sums[:, 6:10] / den).T,
            (sums[:, 10:14] / den).T,
        )
        for k, v in boot.items():
            row[f"{k}{block}_lo"], row[f"{k}{block}_hi"] = np.percentile(v, [2.5, 97.5])
    return row


def grid(src, shares=SHARES):
    base = read(f"grid_{src}_tiny_718_50")
    assert base["train"].all() and base["tagged"].all()
    full = read(f"future_{src}_tiny_718_issue_random_future")
    same(base, full, ("day", "site", "group", "bit", "train"))
    checks, out, raw = [], [], {}
    for share in shares:
        group = [read(f"grid_{src}_tiny_{k}_{share}") for k in FOLDS]
        kept = np.stack([d["train"] for d in group])
        assert (kept.sum(0) == 4).all()
        for k, d in zip(FOLDS, group):
            same(base, d)
            assert int(d["share"]) == share
            keep = d["train"]
            ids = np.flatnonzero(keep)
            common = np.random.default_rng([k, 59677]).permutation(len(ids))[
                : round(abs(share / 50 - 1) * len(ids))
            ]
            tag = keep.copy()
            tag[ids[common]] = False
            np.testing.assert_array_equal(tag, d["tagged"])
            orig = read(f"future_{src}_tiny_{k}_issue_random_future_folds_early")
            same(d, orig, ("day", "group", "site", "bit", "train"))
            if share == 90:
                same(d, orig, ("tagged",))
                err = np.abs(d["cr_16"] - orig["cr_16"])
                checks.append(
                    dict(data=src, fit=k, epoch=16, max_error=err.max(), mean_error=err.mean())
                )
        for epoch in PASSES:
            y = np.stack([d[f"cr_{epoch}"] for d in group]).astype(float)
            assert np.isfinite(y).all() and (y >= 0).all()
            r = (y * kept[:, :, None, None]).sum(0) / 4
            w = (y * (~kept[:, :, None, None])).sum(0)
            raw[epoch, share] = np.concatenate((r, w), axis=2).reshape(-1, 4)
    for epoch in PASSES:
        if epoch in (4, 16):
            err = np.abs(full[f"cr_{epoch}"] - base[f"cr_{epoch}"])
            checks.append(
                dict(data=src, fit=718, epoch=epoch, max_error=err.max(), mean_error=err.mean())
            )
        c = matrix(base[f"cr_{epoch}"], base["bit"]).astype(float).mean(0)
        z = {s: raw[epoch, s] for s in shares}
        for share in shares:
            out.append(summarise(base, src, epoch, share, c, z))
    return out, checks


def full_shift(src):
    # No held-out scores enter the prediction. Refit on all pairs at either extreme.
    prefix = f"future_{src}_tiny_718_issue_random_future"
    base = read(prefix)
    for share, suffix in [(10, "_late"), (90, "_early")]:
        d = read(prefix + suffix)
        same(base, d, ("day", "group", "site", "bit", "train"))
        for epoch in (4, 16, 64):
            tag = f"cr_{epoch}"
            c = matrix(base[tag], base["bit"]).astype(float).mean(0)
            p = predict(c, share)
            observed = relative(*d[tag].reshape(-1, 2).mean(0))
            yield dict(
                data=src,
                epoch=epoch,
                share=share,
                **p,
                observed=observed,
                change=p["balanced"] - observed,
                error=observed - p["predicted"],
            )


def controls(sources):
    for src in sources:
        for model, seed in [("tiny", 342), ("mini", 594)]:
            for task in ("history", "issue"):
                prefix = f"alloc_{src}_{model}_{seed}_{task}_random"
                a, b = read(prefix), read(prefix + "_shared")
                same(a, b, ("site", "group", "day", "train", "tagged", "bit"))
                np.testing.assert_allclose(a["cr_0"], b["cr_0"], atol=1e-5)
                for epoch in (0, 4, 16):
                    for name, subset in [("train", a["train"]), ("held", ~a["train"])]:
                        for scale, d in [("individual", a), ("common", b)]:
                            v = scores(d[f"cr_{epoch}"][subset], d["bit"][subset])
                            yield dict(
                                data=src,
                                model=model,
                                design=task,
                                epoch=epoch,
                                subset=name,
                                scaling=scale,
                                **{k: v[k] for k in ("rate", "advantage", "value", "n")},
                            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical", action="store_true", help="Local approved access only")
    opt = parser.parse_args()
    sources = ["uci"] + (["sense"] if opt.clinical else [])
    results, checks, extremes = [], [], []
    for src in sources:
        rows, tests = grid(src)
        results += rows
        checks += tests
        extremes += list(full_shift(src))
    for label, rows in [
        ("mix", results),
        ("transport", extremes),
        ("replay", checks),
        ("common", list(controls(sources + ["noaa"]))),
    ]:
        df = pd.DataFrame(rows)
        df.to_csv(DEST / (label + ".csv"), index=False)
        if label == "mix":
            print(
                df[df.epoch == 16][
                    [
                        "data",
                        "share",
                        "g",
                        "reused",
                        "withheld",
                        "predicted",
                        "shift",
                        "distortion",
                        "distortion14_lo",
                        "distortion14_hi",
                    ]
                ]
                .round(2)
                .to_string(index=False)
            )
        if label == "replay":
            print("Largest absolute difference on replay", df.max_error.max())


if __name__ == "__main__":
    main()
