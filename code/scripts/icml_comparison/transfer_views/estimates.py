"""Paired estimates. Output only aggregates for the research note."""

import numpy as np
import pandas as pd
from transfer import OUT, ARMS, OFF, ft, MODELS, assigned, split, order, schedule
from comparison_checks import repeat_draws, N

rng = np.random.default_rng(20261221)
WEIGHTS = rng.multinomial(4, [0.25] * 4, size=N)


def boot(x, meta):
    t = repeat_draws(x, *meta, WEIGHTS)
    return np.vstack([t[0], x.mean(1), t[N + 1 :]])


def band(x):
    return [x[0], *np.percentile(x[5:], [2.5, 97.5]), x[1:5].min(), x[1:5].max()]


def gather(src, name, mode, n):
    sweep = mode not in ARMS
    reps, days, counts = [], [], []
    for r in range(4):
        t = h = f = 0
        acc = np.zeros((2, n))
        for i in range(5):
            p = OUT / "folds" / f"{src}_{name}_{mode}_{r}_{i}.npz"
            if not p.exists():
                return
            with np.load(p) as data:
                a, b, c, s = split(n, r, i)
                assert (
                    np.array_equal(a, data["train"])
                    and np.array_equal(c, data["test"])
                    and s == data["seed"]
                )
                if sweep:
                    assert np.array_equal(assigned(n, r), data["assigned"])
                assert data["counts"].sum() == 16 * a.sum()
                if not sweep:
                    ids = order(a, s)
                    assert np.array_equal(np.bincount(ids[ids >= 0], minlength=n), 16 * a)
                    assert np.array_equal(
                        data["counts"], np.bincount(schedule(ids, s, mode)[ids >= 0], minlength=49)
                    )
                counts.append(data["counts"])
                acc += [a, c]
                x = data["cr"].astype(float)
                t += a[:, None] * x / 3
                h += c[:, None] * x
                f += data["future"].astype(float) / 5
        assert np.all(acc[0] == 3) and np.all(acc[1] == 1)
        reps.append(np.column_stack([t, h]))
        days.append(f)
    return np.array(reps), np.array(days), np.sum(counts, 0)


def full(src, meta, late):
    records = []
    for arm in ARMS:
        data = gather(src, "bolt", arm, len(meta[0]))
        if data is None:
            continue
        th, l, counts = data
        a, b, c, d = boot(th, meta).T
        u, v = boot(l, late).T
        gap = 100 * (b / a - d / c)
        if arm == "fixed":
            u0, v0, g0 = u, v, gap
        share = 100 * (1 - counts[15] / counts.sum())
        for key, z in dict(
            train=100 * (1 - b / a),
            held=100 * (1 - d / c),
            gap=gap,
            early=u,
            mid=v,
            early_delta=100 * (u / u0 - 1),
            mid_delta=100 * (v / v0 - 1),
            gap_delta=gap - g0,
            later=100 * (1 - v / u),
        ).items():
            records.append([src, arm, share, key, *band(z)])
    return records


def sweep(src, meta):
    n = len(meta[0])
    a = np.stack([assigned(n, r) for r in range(4)])
    r, j = np.indices(a.shape)
    cells = []
    curves = []
    stats = []
    raw = {}
    for name in MODELS:
        for mode in ("lead", "clock", "aligned") if name == "bolt" else ("lead", "clock"):
            data = gather(src, name, mode, n)
            if data is None:
                continue
            t, h = np.split(data[0], 2, axis=2)
            g = h - t
            diag = g[r, j, a]
            for i in OFF:
                mask = a == i
                cells += [
                    [src, name, mode, i, k, mask.sum(), u, v, v - u]
                    for k, (u, v) in enumerate(zip(t[mask].mean(0), h[mask].mean(0)))
                ]
            # Equal weight per eligible (target, direction) pair. Include only eligible indices at each distance.
            pieces = []
            for d in range(49):
                val = den = m = diff = inner = 0
                for sign in [1, -1] if d else [1]:
                    k = a + sign * d
                    ok = (k >= 0) & (k <= 48)
                    both = (k > 0) & (k < 48)
                    v = g[r, j, k.clip(0, 48)]
                    near = (g[r, j, (k + 1).clip(0, 48)] + g[r, j, (k - 1).clip(0, 48)]) / 2
                    val += ok * v
                    den += ok * diag
                    m += ok.astype(int)
                    diff += both * (v - near)
                    inner += both.astype(int)
                curves.append(
                    [
                        src,
                        name,
                        mode,
                        d,
                        m.sum(),
                        val.sum() / m.sum(),
                        den.sum() / m.sum(),
                        val.sum() / den.sum(),
                    ]
                )
                if d in (0, 1, 7, 8, 15, 16, 24, 32, 40):
                    pieces.append(np.stack([val, den, m, diff, inner], axis=-1))
            z = boot(np.concatenate(pieces, axis=-1), meta)
            tmp = {}
            for d, v in zip((0, 1, 7, 8, 15, 16, 24, 32, 40), np.split(z, len(pieces), axis=-1)):
                gain, base, w, df, mask = v.T
                b = base / w
                tmp[d] = df / mask
                metrics = dict(gain=gain / w, base=b, bump=tmp[d])
                if band(b)[1] > 0:
                    metrics["retained_pct"] = 100 * gain / base
                for metric, y in metrics.items():
                    stats.append([src, name, mode, d, metric, *band(y)])
            raw[name, mode] = tmp
    for mode in ["lead", "clock"]:
        if ("stride16", mode) in raw and ("stride8", mode) in raw:
            for d in (8, 16, 24, 32):
                z = raw["stride8", mode][d] - raw["stride16", mode][d]
                stats.append([src, "stride8_minus_16", mode, d, "bump", *band(z)])
    return cells, curves, stats


def run():
    fulltable = []
    times = []
    matrix = []
    tests = []
    for src in ("sense", "uci"):
        g, days = ft.ordered(src)[-2:]
        meta = (g.repeat(2), days.ravel())
        later = ft.later(src)[-2:]
        fulltable.extend(full(src, meta, later))
        cells, curves, stats = sweep(src, meta)
        times.extend(curves)
        matrix.extend(cells)
        tests.extend(stats)

    def write(name, x, cols):
        if x:
            pd.DataFrame(x, columns=cols.split()).to_csv(OUT / (name + ".csv"), index=False)

    ci = "metric value lo hi min_run max_run"
    write("timing", fulltable, "source arm pct_changed " + ci)
    write("matrix", matrix, "source model mode train evaluate n included excluded gain")
    write("distance", times, "source model mode distance n gain own share")
    write("contrasts", tests, "source model mode distance " + ci)


if __name__ == "__main__":
    run()
