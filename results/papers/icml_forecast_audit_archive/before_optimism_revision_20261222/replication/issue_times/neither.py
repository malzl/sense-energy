"""Endpoint comparisons on targets assigned only to an intermediate origin."""

import os
import argparse
import torch
import numpy as np
import pandas as pd
from fit import train, data, sample, assign, ordered, network, DEST, SEEDS, TIMES
from pathlib import Path

REFERENCE = Path(__file__).parent / "tables/balanced.csv"
from application import weights
from later_scores import prep

SOURCES = ("uci",)


def units(src):
    _, _, j, g, day = ordered(src)
    ids = []
    for site, wd in np.unique(np.stack([j, day[:, 0] % 7], axis=1), axis=0):
        idx = np.flatnonzero((j == site) & (day[:, 0] % 7 == wd))
        ids.extend(idx[: 2 * (len(idx) // 2)])
    return g[ids].repeat(2), day[ids].ravel()


def stats(src, mode, triples, groups, days):
    rows = []
    for choice in [(1,), (2,), (1, 2)]:
        iv = np.concatenate([np.isin(a, choice) for a, x in triples])
        z = np.concatenate([x for a, x in triples])[iv]
        gg, dd = (np.tile(u, len(triples))[iv] for u in (groups, days))

        def measures(t):
            r1, r2, w1, w2 = t.T
            a = 100 * (1 - r2 / r1)
            b = 100 * (1 - w2 / w1)
            return np.stack([r1 - r2, w1 - w2, (w1 - w2) - (r1 - r2), a, b, b - a], axis=-1)

        w = weights(gg, dd, z)
        val = measures(z.mean(0))
        v = measures(w / weights(gg, dd, np.ones((len(gg), 1))))
        row = dict(
            data=src, mode=mode, assigned="".join(map(str, choice)), per_seed=len(z) // len(triples)
        )
        for i, k in enumerate(("train", "held", "diff", "train_pct", "held_pct", "gap")):
            row[k] = val[i]
            row[k + "_lo"], row[k + "_hi"] = np.percentile(v[:, i], [2.5, 97.5])
        assert len(z) == len(choice) * len(groups) * len(triples) // 4
        rows.append(row)
    return rows


def run(src):
    tr, _ = sample(src)
    g, dd = units(src)
    np.testing.assert_array_equal(dd, tr[2])
    net = network("tiny").eval() if torch.cuda.is_available() else None
    folder = DEST / "intermediate"
    folder.mkdir(exist_ok=True)
    ref = pd.read_csv(REFERENCE)
    rows = []
    for mode in ("issue_lead", "target_clock"):
        ds = data(tr, mode, "cuda" if net is not None else "cpu")
        triples = []
        changes = []
        for seed in SEEDS:
            assigned, fold = assign(len(dd), seed)
            cs = []
            for h in range(4):
                fn = folder / f"{src}_{mode}_{seed}_{h}.npy"
                if not fn.exists():
                    res, _ = train(net, ds, None, assigned, fold, seed, h)
                    with fn.with_suffix(".partial").open("wb") as file:
                        np.save(file, res[16])
                    fn.with_suffix(".partial").replace(fn)
                cr = np.load(fn)
                rs = ref.query(
                    "source==@src and mode==@mode and seed==@seed and fold==@h and epoch==16"
                )
                assert len(rs) == 32 and np.isfinite(cr).all()
                for r in rs.itertuples():
                    keep = ((fold != h) == r.used) & (assigned == TIMES.index(r.assigned))
                    assert keep.sum() == r.n
                    changes.append(abs(cr[keep, TIMES.index(r.evaluated)].mean() - r.crps))
                print(src, mode, seed, h, max(changes), flush=True)
                cs.append(cr[:, [0, 3]])
            held = np.arange(4)[:, None] == fold[None, :]
            v = np.stack(cs)
            scores = np.c_[(v * ~held[:, :, None]).sum(0) / 3, (v * held[:, :, None]).sum(0)]
            triples.append((assigned, scores))
        result = pd.DataFrame(stats(src, mode, triples, g, dd))
        for row in result.itertuples():
            q = ref[
                (ref.source == src)
                & (ref["mode"] == mode)
                & (ref.epoch == 16)
                & ref.assigned.isin([TIMES[int(i)] for i in str(row.assigned)])
            ]
            for used, amount in [(True, row.train), (False, row.held)]:

                def avg(k):
                    u = q[(q.used == used) & (q.evaluated == TIMES[k])]
                    return np.average(u.crps, weights=u.n)

                np.testing.assert_allclose(avg(0) - avg(3), amount, rtol=0, atol=1.0e-6)
        result["max_difference"] = max(changes)
        rows.append(result)
        print(result.to_string(index=False), flush=True)
    pd.concat(rows).to_csv(folder / f"{src}_summary.csv", index=False)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=SOURCES, required=True)
    args = parser.parse_args()
    prep()
    torch.set_float32_matmul_precision("high")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(args.source)
    torch.cuda.synchronize()
