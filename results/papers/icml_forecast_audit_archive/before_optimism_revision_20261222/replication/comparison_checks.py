"""Compare transfer under matched training budgets and resample complete repetitions.

The summaries use existing scores only. The weights on dates and organisations
are shared within each comparison. No site or individual output is saved.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import grid_summary as gs
import transfer_estimates as est

grid = gs.grid
N = 3999


def repeat_draws(x, group, dates, counts):
    """Reuse the same draw of complete repetitions for every arm and time."""
    r, n, k = x.shape
    assert (r, n) == (4, len(group)) and n == len(dates)
    assert counts.shape == (N, r) and np.all(counts.sum(1) == r)
    draws = est.weighted(group, dates, x.transpose(1, 0, 2).reshape(n, -1))
    by_run = draws.reshape(N, r, k)
    fixed = by_run.mean(1)
    both = np.einsum("sr,srk->sk", counts / r, by_run)
    return np.vstack([x.mean((0, 1)), fixed, both])


def summary(src, stage, estimates):
    out = []
    for key, x in estimates.items():
        assert x.shape == (1 + 2 * N,) and np.all(np.isfinite(x))
        v = dict(src=src, period=stage, metric=key, estimate=x[0])
        for method, t in zip(("conditional", "joint"), np.split(x[1:], 2), strict=True):
            lo, hi = np.percentile(t, [2.5, 97.5])
            v.update(
                {
                    method + "_lo": lo,
                    method + "_hi": hi,
                    method + "_fraction": np.mean(t > 0),
                }
            )
        out.append(v)
    return out


def sensitivity(src, meta):
    g, d, gf, df = meta.g, meta.d, meta.fg, meta.fd
    compare = {}
    counts = np.random.default_rng(20261221).multinomial(4, [0.25] * 4, size=N)
    earlier, later = {}, {}
    b = est.benefit
    for arm in ("incumbent", "uniform", "native", "midnight"):
        info = [est.pool(src, arm, r, len(g), len(gf), compare) for r in range(4)]
        tr, te, f, _ = zip(*info, strict=True)
        tr, te, f = np.asarray(tr), np.asarray(te), np.asarray(f)
        times = est.ft.assessment(arm)
        ix = [int(np.flatnonzero(times == z)[0]) for z in (336, 351)]
        e = repeat_draws(
            np.concatenate((tr[:, :, ix], te[:, :, ix]), axis=2), g, d, counts
        )
        earlier[arm] = e.T
        later[arm] = repeat_draws(f[:, :, ix], gf, df, counts).T

    def values(a):
        e, m, ew, mw = earlier[a]
        return b(e, m), b(ew, mw), b(ew, mw) - b(e, m), ew - e, mw - m

    t, w, gap, ge, gm = values("incumbent")
    _, _, ugap, uge, ugm = values("uniform")
    e, m = later["incumbent"]
    _, dedicated = later["midnight"]
    ue, um = later["uniform"]
    ne, nm = later["native"]
    rows = summary(
        src,
        "earlier",
        {
            "train": t,
            "held": w,
            "gap": gap,
            "gain_difference": ge - gm,
            "uniform_gap": ugap,
            "narrowing": gap - ugap,
            "uniform_gain_early": uge,
            "uniform_gain_midnight": ugm,
            "reversal": ((t < 0) & (w > 0)).astype(float),
        },
    )
    rows += summary(
        src,
        "later",
        {
            "update": b(e, m),
            "dedicated": b(e, dedicated),
            "extra_points": 100 * (m - dedicated) / e,
            "uniform": b(e, um),
            "sampled": b(e, nm),
            "uniform_early_cost": -b(e, ue),
            "uniform_early_vs_sampled": b(ne, ue),
            "uniform_midnight_vs_sampled": b(nm, um),
            "dedicated_vs_uniform": b(um, dedicated),
        },
    )
    return rows


def shared_selection(val):
    # The common rate and epoch minimise the mean across both schedules.
    # Require at least one update so that both schedules are actually used.
    assert val.shape == (2, 4, 6)
    avg = val.mean(0)[:, 1:]
    assert np.isfinite(avg).all()
    k, e = np.unravel_index(avg.argmin(), avg.shape)
    return k, e + 1


def matched(src, meta, model, decay, plans):
    scores = []
    choices = []
    for i, (tr, va, te) in enumerate(meta.masks):
        cr = []
        for plan in plans:
            with np.load(
                grid.pathof(model, src, i, plan, decay), allow_pickle=False
            ) as z:
                assert (z["src"], z["model"], z["schedule"], z["decay"], z["fold"]) == (
                    src,
                    model,
                    plan,
                    decay,
                    i,
                )
                for key, mask in zip(
                    ("train", "val", "test"), (tr, va, te), strict=True
                ):
                    np.testing.assert_array_equal(z[key], mask)
                assert np.array_equal(z["epochs"], grid.EPOCHS)
                assert np.array_equal(z["rates"], grid.RATES)
                assert z["steps"] == (tr.sum() + 127) // 128
                cr.append(z["cr"].astype(float))
        cr = np.stack(cr)
        np.testing.assert_allclose(cr[0, :, 0], cr[1, :, 0], atol=1e-5, rtol=1e-5)
        k, j = shared_selection(cr[:, :, :, va, :].mean((-1, -2)))
        assert j > 0
        choices.append((grid.RATES[k], grid.EPOCHS[j]))
        scores.append(cr[:, k, j])
    tr, _, te = np.stack(meta.masks, axis=1)
    scores = np.stack(scores)
    t, w = gs.pooling(scores, tr, 3), gs.pooling(scores, te, 1)
    assert t.shape == w.shape == (2, len(meta.g), 2)
    x = np.concatenate([t, w], axis=-1).transpose(1, 0, 2).reshape(len(meta.g), 8)
    z = np.vstack((x.mean(0), est.weighted(meta.g, meta.d, x))).reshape(-1, 2, 4)
    e, m, ew, mw = z.transpose(2, 0, 1)
    delta = est.benefit(ew, mw) - est.benefit(e, m)
    gain = (ew + mw - e - m) / 2
    row = dict(src=src, model=model, decay=decay, first=plans[0], second=plans[1])
    for name, v in {
        "gap_first": delta[:, 0],
        "gap_second": delta[:, 1],
        "narrowing": delta[:, 0] - delta[:, 1],
        "absolute_narrowing": np.abs(delta[:, 0]) - np.abs(delta[:, 1]),
        "gain_first": gain[:, 0],
        "gain_second": gain[:, 1],
        "gain_change": gain[:, 1] - gain[:, 0],
    }.items():
        row[name] = v[0]
        row[name + "_lo"], row[name + "_hi"] = np.percentile(v[1:], [2.5, 97.5])
    for i, (r, n) in enumerate(choices):
        row[f"rate_{i}"] = 10.0 ** (-r)
        row[f"epochs_{i}"] = n
    return row


def run(sources, dest):
    dest.mkdir(exist_ok=True, parents=True)
    repeats, controls = [], []
    for src in sources:
        meta = gs.metadata(src)
        repeats.extend(sensitivity(src, meta))
        print(src, "repetition estimates ready", flush=True)
        for model in grid.MODELS:
            for decay in grid.DECAYS:
                for plans in (("early", "balanced"), ("mix70", "varied")):
                    controls.append(matched(src, meta, model, decay, plans))
    for k, data in (("repetitions", repeats), ("exposure", controls)):
        pd.DataFrame(data).to_csv(dest / f"{k}.csv", index=False, float_format="%.11g")
        print(k, len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", choices=grid.SOURCES, default=grid.SOURCES)
    p.add_argument("--dest", type=Path, default=grid.OUT.parent / "comparison_checks")
    args = p.parse_args()
    run(args.sources, args.dest)
