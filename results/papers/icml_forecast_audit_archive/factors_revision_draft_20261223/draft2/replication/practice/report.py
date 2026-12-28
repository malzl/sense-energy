"""Pooled estimates and intervals for studies A to F. Reads per-day losses, writes aggregates.

    python report.py            # every study with complete fits
"""

import sys

import design as D
import numpy as np
import pandas as pd

N = 3999
RUNS = np.random.default_rng(20261221).multinomial(4, [0.25] * 4, size=N)  # as in the paper
EARLY, LATE = 1, 16  # columns of design.VIEWS: 16:30 and midnight with the full context
SHORT = {48: 17, 96: 18, 192: 19}
TABLES = D.OUT / "tables"


def draws(parts, counts=RUNS):
    """Rows: pooled mean, one mean per repetition, then draws that weight trusts or customers and 14-day
    periods and resample the repetitions. Repetitions may score different days."""
    x, g, day = (np.concatenate([p[k] for p in parts]) for k in range(3))
    run = np.repeat(np.arange(len(parts)), [len(p[0]) for p in parts])
    g = np.unique(g, return_inverse=True)[1]
    b = (day - day.min()) // 14
    n, m, r = g.max() + 1, b.max() + 1, len(parts)
    cell = np.zeros((r, n * m, x.shape[1] + 1))
    np.add.at(cell, (run, g * m + b), np.c_[np.ones(len(x)), x])
    rng = np.random.default_rng(744103)
    u, w = rng.exponential(size=(N, n)), rng.exponential(size=(N, m))
    z = (u[:, :, None] * w[:, None]).reshape(N, -1) @ cell
    z = z[..., 1:] / z[..., :1]
    single = np.stack([p[0].mean(0) for p in parts])
    if counts is None or counts.shape[1] != r:
        counts = np.random.default_rng(20261221).multinomial(r, [1 / r] * r, size=N)
    return np.vstack([single.mean(0), single, np.einsum("sr,rsk->sk", counts / r, z)])


def band(z, runs=4):
    return [z[0], *np.percentile(z[1 + runs :], [2.5, 97.5]), z[1 : 1 + runs].min(), z[1 : 1 + runs].max()]


def cut(a, b):
    return 100 * (1 - b / a)


def load(tag, src, model, arm, share, reps, g):
    """Per repetition: in-sample and held-out losses (days, stages x views), trust and day."""
    *_, day = D.electricity(src)
    parts, info, future = [], [], []
    for rep in reps:
        inn = out = 0
        a = b = 0
        for fold in range(D.FOLDS):
            path = D.OUT / tag / f"{src}-{model}-{arm}-{share:g}-{rep}-{fold}.npz"
            if not path.exists():
                return None
            with np.load(path) as f:
                ids, tr, te, cr = f["ids"], f["train"], f["test"], f["cr"].astype(float)
                info.append([rep, fold, int(f["n"]), *f["updates"]])
                future.append(f["future"].astype(float))
            z = cr.transpose(1, 0, 2)
            inn = inn + z * tr[:, None, None]
            out = out + z * te[:, None, None]
            a, b = a + tr.astype(int), b + te
        assert (a >= 2).all() and (b == 1).all()
        n = len(ids)
        parts.append((np.concatenate([(inn / a[:, None, None]).reshape(n, -1), out.reshape(n, -1)], 1), g[ids], day[ids]))
    return parts, np.array(info), np.array(future), cr.shape[0]


def record(rows, key, z, runs):
    rows.append([*key, *band(z, runs)])


def backtests(rows, key, z, stages, runs):
    """Benefits of the midnight update in-sample and held out, their gap, optimism and the kink at 16:30."""
    k = len(D.VIEWS)
    inn, out = (q.reshape(len(z), stages, k) for q in np.split(z, 2, axis=1))
    for s in range(stages):
        i, o = inn[:, s], out[:, s]
        r = o - i
        vals = dict(
            in_early=i[:, EARLY], in_late=i[:, LATE], out_early=o[:, EARLY], out_late=o[:, LATE],
            train=cut(i[:, EARLY], i[:, LATE]), held=cut(o[:, EARLY], o[:, LATE]),
            R_early=r[:, EARLY], R_late=r[:, LATE], R_difference=r[:, EARLY] - r[:, LATE],
        )
        vals["gap"] = vals["held"] - vals["train"]
        for name, q in (("kink_in", i), ("kink_out", o)):
            vals[name] = 100 * ((q[:, 0] + q[:, 2]) / 2 - q[:, 1]) / q[:, 1]  # % of the loss on the same dates
        for c, v in SHORT.items():  # benefit of the full context over a shorter one, both at 16:30
            t, h = cut(i[:, v], i[:, EARLY]), cut(o[:, v], o[:, EARLY])
            vals |= {f"train_over_{c}": t, f"held_over_{c}": h, f"gap_over_{c}": h - t}
        for name, v in vals.items():
            record(rows, [*key, s, name], v, runs)
        for v in range(k):
            record(rows, [*key, s, f"optimism_{v}"], r[:, v], runs)


def gaps(z, stages):
    """In-sample gap at every stage, one column each."""
    inn, out = (q.reshape(len(z), stages, len(D.VIEWS)) for q in np.split(z, 2, axis=1))
    return cut(out[:, :, EARLY], out[:, :, LATE]) - cut(inn[:, :, EARLY], inn[:, :, LATE])


def larger(group):
    """Gap of the larger Chronos-Bolt models minus that of the smallest after the same passes, in the same draws."""
    rows, share = [], D.SHARES[2]
    for src in D.SOURCES:
        z, days = {}, None
        for size in ("tiny", "mini", "small", "base"):
            got = load("passes" if size == "tiny" else "sizes", src, f"bolt_{size}", "early", share, range(D.REPS), group[src])
            if got is None:
                break
            days = days or [p[2] for p in got[0]]
            assert all(np.array_equal(p[2], q) for p, q in zip(got[0], days, strict=True))
            z[size] = gaps(draws(got[0]), got[3])
            for s in range(1, got[3]) if size != "tiny" else ():
                record(rows, ["sizes", src, f"bolt_{size}", "early", share, D.REPS, s, "gap_minus_tiny"], (z[size] - z["tiny"])[:, s], D.REPS)
    return rows


def studies():
    every = range(D.REPS)
    for src in D.SOURCES:
        for arm in ("early", "late", "random", "windows"):
            yield "default", src, "bolt_tiny", arm, 1.0, every
        for arm, shares in (("early", D.SHARES), ("early96", D.SHARES[1:])):
            for f in shares:
                yield "passes", src, "bolt_tiny", arm, f, every
        for size in ("mini", "small", "base"):
            yield "sizes", src, f"bolt_{size}", "early", D.SHARES[2], every
        yield "chronos2", src, "c2", "early", 1.0, range(1)
        for arm in ("windows", "windows_mixed"):
            yield "scratch", src, "bolt_scratch", arm, 1.0, range(2)


def trees(src):
    """LightGBM: every day scored, absolute error."""
    rows = []
    _, _, _, g, day = D.electricity(src)
    for arm in ("default", "large", "large_midnight", "large_both"):
        parts, size = [], []
        for rep in range(D.REPS):
            files = [D.OUT / "trees" / f"{src}-{arm}-{rep}-{k}.npz" for k in range(D.FOLDS)]
            if not all(p.exists() for p in files):
                continue
            inn = out = a = b = 0
            for p in files:
                with np.load(p) as f:
                    e, tr, te = f["err"].astype(float), f["train"], f["test"]
                    size.append(int(f["trees"]))
                inn, out, a, b = inn + e * tr[:, None], out + e * te[:, None], a + tr.astype(int), b + te
            ok = a > 0
            assert (b == 1).all()
            parts.append((np.concatenate([inn[ok] / a[ok, None], out[ok]], 1), g[ok], day[ok]))
        if not parts:
            continue
        z = draws(parts)
        t, h = cut(z[:, 0], z[:, 1]), cut(z[:, 2], z[:, 3])
        for name, v in dict(in_early=z[:, 0], in_late=z[:, 1], out_early=z[:, 2], out_late=z[:, 3], train=t, held=h,
                            gap=h - t, R_early=z[:, 2] - z[:, 0], R_late=z[:, 3] - z[:, 1]).items():
            rows.append(["trees", src, "lightgbm", arm, 1.0, len(parts), 0, name, *band(v, len(parts))])
        rows.append(["trees", src, "lightgbm", arm, 1.0, len(parts), 0, "trees", np.median(size), min(size), max(size), np.nan, np.nan])
    return rows


COLS = ["study", "src", "model", "arm", "share", "reps", "stage", "metric", "value", "lo", "hi", "min_run", "max_run"]


def main(only):
    TABLES.mkdir(parents=True, exist_ok=True)
    rows, info, sizes = [], [], {}
    group = {s: D.electricity(s)[3] for s in D.SOURCES}
    for tag, src, model, arm, share, reps in studies():
        if only and tag not in only:
            continue
        got = load(tag, src, model, arm, share, reps, group[src])
        if got is None:
            print("incomplete", tag, src, model, arm, share)
            continue
        parts, meta, future, stages = got
        key = [tag, src, model, arm, share, len(parts)]
        z = draws(parts)
        backtests(rows, key, z, stages, len(parts))
        if (tag, arm) == ("passes", "early"):
            sizes[src, share] = gaps(z, stages)
        info += [[*key[:5], *m[:3], "/".join(map(str, m[3:]))] for m in meta]
        if future.size:
            rows += forward(key, src, future.reshape(len(parts), D.FOLDS, -1, 2).mean(1))
    for src in D.SOURCES:  # all days minus a sixteenth, in the same draws
        many, few = (sizes.get((src, f)) for f in (D.SHARES[0], D.SHARES[2]))
        if many is not None and few is not None:
            for s in range(1, many.shape[1]):
                record(rows, ["passes", src, "bolt_tiny", "early", 1.0, D.REPS, s, "gap_minus_sixteenth"], (many - few)[:, s], D.REPS)
    if not only or "sizes" in only:
        rows += larger(group)
    if not only or "trees" in only:
        for s in D.SOURCES:
            rows += trees(s)
    d = pd.DataFrame(rows, columns=COLS)
    name = "_".join(only) or "all"
    d.to_csv(TABLES / f"studies_{name}.csv", index=False, float_format="%.6g")
    if info:
        pd.DataFrame(info, columns=["study", "src", "model", "arm", "share", "rep", "fold", "n", "updates"]).to_csv(TABLES / f"fits_{name}.csv", index=False)
    return d


def forward(key, src, x):
    """Later dates: loss at both origins, mean over the five fits of a repetition."""
    import forecast_transfer as ft

    g, day = ft.later(src)[-2:]
    z = draws([(v, g, day) for v in x])
    rows = []
    for name, v in dict(later_early=z[:, 0], later_late=z[:, 1], later=cut(z[:, 0], z[:, 1])).items():
        record(rows, [*key, 1, name], v, len(x))
    return rows


def across(src):
    """Later dates, all four schedules of study A in the same draws. The reference is the 16:30 forecast of
    the model trained at 16:30."""
    import forecast_transfer as ft

    arms = ("early", "late", "random", "windows")
    x = np.zeros((D.REPS, D.FOLDS, len(ft.later(src)[-1]), 8))
    for a, arm in enumerate(arms):
        for rep, fold in np.ndindex(D.REPS, D.FOLDS):
            with np.load(D.OUT / "default" / f"{src}-bolt_tiny-{arm}-1-{rep}-{fold}.npz") as f:
                x[rep, fold, :, 2 * a : 2 * a + 2] = f["future"]
    g, day = ft.later(src)[-2:]
    z = draws([(v, g, day) for v in x.mean(1)])
    rows = []
    for a, arm in enumerate(arms):
        early, late = z[:, 2 * a], z[:, 2 * a + 1]
        for name, v in dict(early=early, late=late, same=cut(early, late), total=cut(z[:, 0], late),
                            early_change=-cut(z[:, 0], early), late_change=-cut(z[:, 3], late)).items():
            rows.append([src, arm, name, *band(v)])
    return rows


def policy():
    rows = [r for s in D.SOURCES for r in across(s)]
    d = pd.DataFrame(rows, columns=["src", "arm", "metric", "value", "lo", "hi", "min_run", "max_run"])
    d.to_csv(TABLES / "later_default.csv", index=False, float_format="%.6g")
    return d


if __name__ == "__main__":
    policy() if sys.argv[1:] == ["policy"] else main(sys.argv[1:])
