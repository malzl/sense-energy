"""Recalculate effects of changing forecast inputs on CRPS for withheld dates."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "results/experiments/icml_comparison"
SCORES = BASE / "recall"
TABLE = ROOT / "results/papers/icml_forecast_audit/replication/tables"
OUT = BASE / "followup/remedy"
SOURCE = ("sense", "uci")
PASSES = (1, 2, 4, 8, 16)


def get(name):
    with np.load(SCORES / f"{name}.npz") as f:
        return {
            k: f[k]
            for k in f.files
            if (
                k in ("day", "group", "site", "train", "tagged", "bit")
                or k.startswith("future_")
                or k.startswith("cr_")
            )
        }


def weight(g, d, y, block):
    _, g = np.unique(g, return_inverse=True)
    b = (d - d.min()) // block
    n, m = g.max() + 1, b.max() + 1
    totals = np.zeros((n, m, y.shape[1]))
    np.add.at(totals, (g, b), y)
    rng = np.random.default_rng(744103)
    u, v = rng.exponential(size=(3999, n)), rng.exponential(size=(3999, m))
    return np.einsum("ij,ik,jkl->il", u, v, totals, optimize=True)


def reduction(x, y):
    return 100 * (1 - y / x)


def comparison(g, j, d, x, y, **attrs):
    assert x.shape == y.shape == (len(g), 2) and len(d) == len(j) == len(g)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert (x >= 0).all() and (y >= 0).all()
    a = np.column_stack([x, x.mean(1)])
    b = np.column_stack([y, y.mean(1)])
    rows = []
    for i, task in enumerate(("first", "second", "average")):
        wins = [a[j == site, i].mean() > b[j == site, i].mean() for site in np.unique(j)]
        drops = [
            reduction(a[g != group, i].mean(), b[g != group, i].mean()) for group in np.unique(g)
        ]
        u, v = a[:, i].mean(), b[:, i].mean()
        rows.append(
            dict(
                **attrs,
                task=task,
                cases=len(a),
                series=len(wins),
                wins=sum(wins),
                fixed=u,
                changed=v,
                reduction=reduction(u, v),
                min_leavegroup=min(drops),
                max_leavegroup=max(drops),
            )
        )
    for block in (14, 28):
        z = weight(g, d, np.column_stack([a, b]), block)
        lo, hi = np.percentile(reduction(z[:, :3], z[:, 3:]), (2.5, 97.5), axis=0)
        for i, row in enumerate(rows):
            row[f"lo{block}"], row[f"hi{block}"] = lo[i], hi[i]
    return rows


def chronological():
    published = pd.read_csv(TABLE / "application.csv")
    p = published.set_index(["data", "design", "regime", "epoch"])
    for src in SOURCE:
        for design in ("issue", "scale"):
            prefix = f"future_{src}_tiny_718_{design}"
            options = [("original", "_random_future", "_random_future_rotated")]
            if design == "issue":
                options.append(("second", "_future", "_future_rotated"))
            for start, s, t in options:
                a, b = get(prefix + s), get(prefix + t)
                for k in (
                    "day",
                    "site",
                    "group",
                    "bit",
                    "future_j",
                    "future_group",
                    "future_day",
                    "future_cr_0",
                ):
                    np.testing.assert_array_equal(a[k], b[k])
                g, j, d = [a["future_" + key] for key in ("group", "j", "day")]
                assert (a["day"].max() * 48 + 47) < (d.min() * 48 - 351)
                for e in (4, 16, 64):
                    x, y = a[f"future_cr_{e}"], b[f"future_cr_{e}"]
                    result = comparison(
                        g,
                        j,
                        d,
                        x,
                        y,
                        data=src,
                        design=design,
                        start=start,
                        fixed_epoch=e,
                        changed_epoch=e,
                        sample="all",
                    )
                    if start == "original":
                        old = p.loc[(src, design, "same_start", e)]
                        r = result[-1]
                        np.testing.assert_allclose(
                            [r["reduction"], r["lo14"], r["hi14"], r["lo28"], r["hi28"]],
                            [
                                old.later_change,
                                old.change14_lo,
                                old.change14_hi,
                                old.change28_lo,
                                old.change28_hi,
                            ],
                        )
                    yield from result
                # Choose each training length on the initial quarter of calendar time,
                # evaluate on the remaining three quarters. The comparison is retrospective.
                cutoff = d.min() + (d.max() - d.min() + 1) // 4
                valid = d < cutoff - 1
                later = d >= cutoff

                def choose(m, valid=valid, later=later):
                    e = min((0, 4, 16, 64), key=lambda step: m[f"future_cr_{step}"][valid].mean())
                    return e, m[f"future_cr_{e}"][later]

                f, x = choose(a)
                q, y = choose(b)
                yield from comparison(
                    g[later],
                    j[later],
                    d[later],
                    x,
                    y,
                    data=src,
                    design=design,
                    start=start,
                    fixed_epoch=f,
                    changed_epoch=q,
                    sample="after_selection",
                )


def fivefold():
    published = pd.read_csv(TABLE / "vary_fold.csv").set_index(["data", "regime", "epoch"])
    for src in SOURCE:
        ref = get(f"future_{src}_tiny_718_issue_random_future")
        g, j, d = ref["group"].repeat(2), ref["site"].repeat(2), ref["day"].ravel()
        arms = ("undiluted", "variable_alone", "fixed", "variable")
        fits = {k: [get(f"vary_fold_{src}_{t}_{k}_16") for t in range(840, 845)] for k in arms}
        for idx in range(5):
            for k in arms:
                for key in ("train", "bit", "tagged"):
                    np.testing.assert_array_equal(fits[k][idx][key], fits["fixed"][idx][key])
        mask = np.stack([r["train"] for r in fits["fixed"]])
        assert (mask.sum(0) == 4).all()
        for e in PASSES:
            y = {}
            for arm in arms:
                scores = np.stack([r[f"cr_{e}"] for r in fits[arm]])
                y[arm] = np.sum(scores * (~mask)[:, :, None, None], axis=0).reshape(-1, 2)
                record = published.loc[(src, arm, e)]
                np.testing.assert_allclose(
                    y[arm].mean(0), [record.withheld_early, record.withheld_midnight]
                )
            for a, b in (
                ("undiluted", "variable_alone"),
                ("fixed", "variable"),
                ("undiluted", "fixed"),
                ("variable_alone", "variable"),
            ):
                yield from comparison(
                    g, j, d, y[a], y[b], data=src, epoch=e, baseline=a, alternative=b
                )


def sparse():
    # Held-out dates on a separate random split. With the exceptions marked in the data,
    # these fits have different starting assignments, even though the same date pairs are held out.
    for src in SOURCE + ("noaa",):
        for design in ("issue", "history", "scale"):
            prefix = f"alloc_{src}_tiny_342_{design}"
            a, b = get(prefix + ("" if design == "scale" else "_random")), get(prefix + "_rotated")
            for key in ("train", "day", "group", "site", "cr_0"):
                np.testing.assert_array_equal(a[key], b[key])
            same = np.array_equal(a["bit"], b["bit"])
            held = ~a["train"]
            for e in (4, 16, 64):
                x, y = [z[f"cr_{e}"][held].reshape(-1, 2) for z in (a, b)]
                yield from comparison(
                    a["group"][held].repeat(2),
                    a["site"][held].repeat(2),
                    a["day"][held].ravel(),
                    x,
                    y,
                    data=src,
                    design=design,
                    epoch=e,
                    same_start=same,
                )


def learning_rate():
    published = pd.read_csv(TABLE / "modern.csv")
    for src in SOURCE:
        folds = {
            rate: [get(f"modern_{src}_{seed}_70_{rate}") for seed in range(840, 845)]
            for rate in (5, 6)
        }
        for a, b in zip(folds[5], folds[6], strict=True):
            for key in ("day", "train", "site", "group", "tagged", "bit", "cr_0"):
                np.testing.assert_array_equal(a[key], b[key])
        mask = np.stack([r["train"] for r in folds[5]])
        assert np.all(mask.sum(0) == 4)
        ref = folds[5][0]
        g, j, d = ref["group"].repeat(2), ref["site"].repeat(2), ref["day"].ravel()
        for e in PASSES:
            x, y = [
                (np.stack([r[f"cr_{e}"] for r in folds[rate]]) * (~mask)[:, :, None, None])
                .sum(0)
                .reshape(-1, 2)
                for rate in [5, 6]
            ]
            for _rate, z in [(5, x), (6, y)]:
                row = published.query(
                    "data==@src and model=='chronos2' and epoch==@e and rate==@_rate"
                ).iloc[0]
                np.testing.assert_allclose(z.mean(0), [row.early, row.midnight])
            yield from comparison(
                g, j, d, x, y, data=src, epoch=e, baseline="1e-5", alternative="1e-6"
            )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for f in (chronological, fivefold, sparse, learning_rate):
        df = pd.DataFrame(f())
        print(f.__name__, len(df), flush=True)
        df.to_csv(OUT / f"{f.__name__}.csv", index=False)
