"""Bias of the in-sample backtest where the earlier summaries hold only the gap in percentage points.

Bias = 100 [R(s) - R(t)] / L_out(s), as in factors.py. Every part repeats the losses, weights and draws of the script
that made the published summary and checks that its gap comes out again.
    resampled      main experiment, trained at 16:30: intervals with the fits kept and with repetitions resampled
    targets        alternating targets by the origin they met first, eight datasets
    intermediate   targets trained at an origin between the two compared
    contrasts      differences between training sets, model sizes and numbers of passes, and the zones of the confirmation
    weighting      eight datasets: reduction by alternating the origin, and one weight for all series in a period
    level          eight datasets, alternating: optimism left at the update against the ratio of the two held-out losses
                   (not planned, found after the results of study L)

    python bias_parts.py resampled        # or targets, intermediate, contrasts, weighting, level
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
CODE = ROOT / "code/scripts/icml_comparison"
OUT = ROOT / "results/experiments/icml_comparison/practice/tables"
PAPER = ROOT / "results/papers/icml_forecast_audit/replication"
part = sys.argv[1] if len(sys.argv) > 1 else ""
sys.path[:0] = [
    str(CODE / d)
    for d in dict(
        targets=("domains", "families", "transfer_views"),
        weighting=("domains", "families", "transfer_views"),
        level=("domains", "families", "transfer_views"),
        intermediate=("recall/intermediate", "recall"),
        contrasts=(),
    ).get(part, ("recall",))
]


def gap(a, b, x, y):
    return 100 * (b / a - y / x)


def bias(a, b, x, y):
    """In-sample losses a, b and held-out losses x, y at the earlier and the later origin."""
    return 100 * ((x - a) - (y - b)) / x


def agree(new, old):
    np.testing.assert_allclose(new, old, rtol=1e-5, atol=1e-5)


def ends(v):
    return np.percentile(v, [2.5, 97.5])


def resampled():
    import comparison_checks as cc
    import grid_summary as gs
    import transfer_estimates as est

    old = pd.read_csv(PAPER / "tables/repetitions.csv").set_index(["src", "metric"])
    counts = np.random.default_rng(20261221).multinomial(4, [0.25] * 4, size=cc.N)
    rows = []
    for src in ("sense", "uci"):
        meta, z, compare = gs.metadata(src), {}, {}
        for arm in (
            "incumbent",
            "uniform",
            "native",
            "midnight",
        ):  # the order fixes the checks in est.pool
            tr, te, *_ = zip(
                *(est.pool(src, arm, r, len(meta.g), len(meta.fg), compare) for r in range(4)),
                strict=True,
            )
            t = est.ft.assessment(arm)
            at = [int(np.flatnonzero(t == k)[0]) for k in (336, 351)]
            z[arm] = cc.repeat_draws(
                np.concatenate([np.stack(tr)[:, :, at], np.stack(te)[:, :, at]], 2),
                meta.g,
                meta.d,
                counts,
            ).T
        both = {f.__name__: [f(*z[a]) for a in ("incumbent", "uniform")] for f in (gap, bias)}
        for f, (one, many) in both.items():
            for name, v in ((f, one), (f"{f}_narrowing", one - many), (f"{f}_random", many)):
                a, b = np.split(v[1:], 2)
                rows.append([src, name, v[0], *ends(a), *ends(b)])
                if name in ("gap", "gap_narrowing"):
                    ref = old.loc[(src, name.replace("gap_", ""))]
                    agree(
                        rows[-1][2:],
                        ref[
                            ["estimate", "conditional_lo", "conditional_hi", "joint_lo", "joint_hi"]
                        ].astype(float),
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "src",
            "metric",
            "estimate",
            "conditional_lo",
            "conditional_hi",
            "joint_lo",
            "joint_hi",
        ],
    )


def targets():
    import halves as h
    from dual_stats import band, boot

    old = pd.read_csv(PAPER / "domains/tables/halves.csv", dtype={"stage": str}).query(
        "metric == 'gap'"
    )
    old = old.set_index(["model", "source", "arm", "stage", "half"]).sort_index()
    rows = []
    for src in h.SOURCES:
        meta, _ = h.stats(src)
        n = len(meta[0])
        for name in h.MODELS:
            for arm in h.ARMS:
                x = h.columns(name, src, arm, n)
                for s, stage in enumerate(h.STAGES):
                    z = boot(x[s].reshape(4, n, 10), meta).reshape(-1, 2, 5)
                    v = {}
                    for half, q in (
                        ("all", z.sum(1)),
                        ("first_early", z[:, 0]),
                        ("first_update", z[:, 1]),
                    ):
                        q = (q[:, 1:] / q[:, :1]).T
                        v[half] = bias(*q)
                        ref = old.loc[(name, src, arm, str(stage), half)]
                        agree(band(gap(*q))[:3], ref[["value", "lo", "hi"]].astype(float))
                    v["contrast"] = v["first_early"] - v["first_update"]
                    rows += [[name, src, arm, stage, half, *band(q)[:3]] for half, q in v.items()]
        print(src, flush=True)
    return pd.DataFrame(
        rows, columns=["model", "source", "arm", "stage", "half", "value", "lo", "hi"]
    )


def intermediate():
    import neither as h

    old = pd.read_csv(PAPER / "tables/intermediate.csv").set_index(["data", "mode", "assigned"])
    rows = []
    for src in h.SOURCES:
        g, day = h.units(src)
        for mode in ("issue_lead", "target_clock"):
            sets = []
            for seed in h.SEEDS:
                assigned, fold = h.assign(len(day), seed)
                v = np.stack(
                    [
                        np.load(h.DEST / "intermediate" / f"{src}_{mode}_{seed}_{k}.npy")[:, [0, 3]]
                        for k in range(4)
                    ]
                )
                held = np.arange(4)[:, None] == fold[None, :]
                sets.append(
                    (
                        assigned,
                        np.c_[(v * ~held[:, :, None]).sum(0) / 3, (v * held[:, :, None]).sum(0)],
                    )
                )
            for choice in ((1,), (2,), (1, 2)):
                keep = np.concatenate([np.isin(a, choice) for a, _ in sets])
                z = np.concatenate([x for _, x in sets])[keep]
                gg, dd = (np.tile(u, len(sets))[keep] for u in (g, day))
                w = h.weights(gg, dd, z) / h.weights(gg, dd, np.ones((len(gg), 1)))
                key = (src, mode, int("".join(map(str, choice))))
                v, q = bias(*w.T), gap(*w.T)
                agree(
                    [gap(*z.mean(0)), *ends(q)],
                    old.loc[key, ["gap", "gap_lo", "gap_hi"]].astype(float),
                )
                rows.append([*key, bias(*z.mean(0)), *ends(v)])
    return pd.DataFrame(rows, columns=["data", "mode", "assigned", "value", "lo", "hi"])


def contrasts():
    import confirm as C
    import confirm_report as cr
    import design as D
    import report as r

    old = pd.concat([pd.read_csv(OUT / f"studies_{k}.csv") for k in ("passes", "sizes")]).query(
        "arm == 'early'"
    )
    old = old.set_index(["src", "model", "share", "stage", "metric"]).sort_index()
    planned = (
        pd.read_csv(OUT / "confirm.csv").set_index(["src", "arm", "passes", "metric"]).sort_index()
    )
    rows, few = [], D.SHARES[2]

    def add(check, src, name, p, v, ref):
        """v: draws of the gap and of the bias. ref: the published interval of the gap."""
        agree(r.band(v[0])[:3], ref[["value", "lo", "hi"]].astype(float))
        rows.append([check, src, name, p, *r.band(v[1])[:3]])

    for src in D.SOURCES:
        group, z = D.electricity(src)[3], {}
        for key, tag, model, share in (
            ("all", "passes", "bolt_tiny", 1.0),
            ("tiny", "passes", "bolt_tiny", few),
            *((k, "sizes", f"bolt_{k}", few) for k in ("mini", "small", "base")),
        ):
            parts, _, _, stages = r.load(tag, src, model, "early", share, range(D.REPS), group)
            inn, out = (
                q.reshape(len(q), stages, len(D.VIEWS)) for q in np.split(r.draws(parts), 2, axis=1)
            )
            x = inn[:, :, r.EARLY], inn[:, :, r.LATE], out[:, :, r.EARLY], out[:, :, r.LATE]
            z[key] = np.stack([gap(*x), bias(*x)])
        for k in range(1, stages):
            add(
                "all days minus a sixteenth",
                src,
                "bolt_tiny",
                2 ** (k - 1),
                (z["all"] - z["tiny"])[:, :, k],
                old.loc[(src, "bolt_tiny", 1.0, k, "gap_minus_sixteenth")],
            )
            for size in ("mini", "small", "base"):
                add(
                    "larger minus smallest",
                    src,
                    f"bolt_{size}",
                    2 ** (k - 1),
                    (z[size] - z["tiny"])[:, :, k],
                    old.loc[(src, f"bolt_{size}", few, k, "gap_minus_tiny")],
                )
    for src in C.FOLDER:
        _, _, series, day = C.data(src)["train"]
        for arm in C.ARMS:
            parts, _ = cr.load(src, arm, day)

            def both(keep, unit, k, parts=parts, day=day):
                """Gap and bias after the k-th number of passes for some series, with one weight per unit."""
                c = slice(2 * k, 2 * k + 2)
                a, b = np.split(
                    r.draws([(p[keep], unit[keep], day[keep]) for p in parts]), 2, axis=1
                )
                x = *a[:, c].T, *b[:, c].T
                return np.stack([gap(*x), bias(*x)])

            every, last = np.ones(len(series), bool), len(C.STAGES)
            if arm == "early":
                add(
                    "eight passes minus one",
                    src,
                    "tfm25",
                    8,
                    both(every, series, last) - both(every, series, 1),
                    planned.loc[(src, arm, 8, "growth")],
                )
            if src == "gfc12":
                same = np.isin(series, cr.SAME)
                add(
                    f"one weight for similar zones, {arm}",
                    src,
                    "tfm25",
                    8,
                    both(every, np.where(same, cr.SAME[0], series), last),
                    planned.loc[(src, arm, 8, "gap_merged")],
                )
                for k, p in enumerate(C.STAGES, 1):
                    add(
                        f"similar zones alone, {arm}",
                        src,
                        "tfm25",
                        p,
                        both(same, series, k),
                        planned.loc[(src, arm, p, "gap_equal")],
                    )
    return pd.DataFrame(rows, columns=["check", "src", "model", "passes", "value", "lo", "hi"])


def weighting():
    import domain_scores as ds
    from arms import saved
    from dual_stats import band, boot
    from panels import SOURCES, fit, tr

    old = (
        pd.read_csv(PAPER / "domains/tables/sensitivity.csv")
        .set_index(["model", "source", "weights", "metric"])
        .sort_index()
    )
    rows = []
    for src in SOURCES:
        meta, _ = ds.stats(src)
        n = len(meta[0])
        for name in ds.MODELS:
            x = np.zeros((4, n, 8))
            for a, (r, i) in ((a, ri) for a in range(2) for ri in np.ndindex(4, 5)):
                train, val, test, _ = tr.split(n, r, i)
                with np.load(saved(f"{name}-{src}-{r}-{i}-{fit.ARMS[a]}.npz")) as f:
                    cr = f["cr"].astype(float)
                c = cr[cr[:, val].mean((1, 2)).argmin()]
                x[r, :, 4 * a : 4 * a + 2] += c * train[:, None] / 3
                x[r, :, 4 * a + 2 : 4 * a + 4] += c * test[:, None]
            for weights, unit in (
                ("series_and_dates", meta),
                ("dates_only", (np.zeros(n, int), meta[1])),
            ):
                z = boot(x, unit)
                one, two = z[:, :4].T, z[:, 4:].T
                for arm, q in (("fixed", one), ("alternate", two)):
                    agree(
                        band(gap(*q))[:3],
                        old.loc[(name, src, weights, f"gap_{arm}"), ["value", "lo", "hi"]].astype(
                            float
                        ),
                    )
                    rows.append([name, src, weights, arm, *band(bias(*q))[:3]])
                rows.append(
                    [
                        name,
                        src,
                        weights,
                        "reduction",
                        *band(np.abs(bias(*one)) - np.abs(bias(*two)))[:3],
                    ]
                )
        print(src, flush=True)
    return pd.DataFrame(rows, columns=["model", "source", "weights", "metric", "value", "lo", "hi"])


def level():
    """Rank correlation over the 24 cases after 16 passes. Noise that both quantities share would raise it, so it is
    also computed with one quantity from a random half of the dates and the other from the remaining half."""
    import domain_scores as ds
    from arms import saved
    from panels import SOURCES, fit, tr
    from scipy.stats import spearmanr

    def left(m):
        return (m[..., 3] - m[..., 1]) / (m[..., 2] - m[..., 0])

    def ratio(m):
        return m[..., 3] / m[..., 2]

    rng, full, halves = np.random.default_rng(20261223), [], []
    for src in SOURCES:
        meta, _ = ds.stats(src)
        n, days = len(meta[0]), np.unique(meta[1])
        first = np.stack(
            [np.isin(meta[1], rng.permutation(days)[: len(days) // 2]) for _ in range(200)]
        )
        weight = np.stack([first, ~first]).astype(float)
        weight /= weight.sum(-1, keepdims=True)
        for name in ds.MODELS:
            x = np.zeros((n, 4))
            for r, i in np.ndindex(4, 5):
                train, _, test, _ = tr.split(n, r, i)
                with np.load(saved(f"{name}-{src}-{r}-{i}-{fit.ARMS[1]}.npz")) as f:
                    c = f["cr"][-1].astype(float)
                x[:, :2] += c * train[:, None] / 3
                x[:, 2:] += c * test[:, None]
            full.append([name, src, 100 * left(x.mean(0)), 100 * ratio(x.mean(0))])
            halves.append(
                np.stack([f(weight @ x) for f in (left, ratio)])
            )  # quantity x half x draw
    d = pd.DataFrame(full, columns=["model", "src", "left", "ratio"]).set_index(["model", "src"])
    old = pd.read_csv(OUT / "factors.csv").query(
        "study == 'domains' and trained == 'both' and setting == '16'"
    )
    old = old.set_index(["model", "src"]).loc[d.index]
    np.testing.assert_allclose(d.left, old.kept, rtol=1e-4)
    np.testing.assert_allclose(d.ratio, 100 - old.held, rtol=1e-4)
    rows = [["all dates", "all", spearmanr(d.left, d.ratio).statistic, np.nan, np.nan]]
    rows += [
        ["all dates", m, spearmanr(q.left, q.ratio).statistic, np.nan, np.nan]
        for m, q in d.groupby("model")
    ]
    h = np.stack(halves, -1)  # quantity x half x draw x case
    for label, other in (("same half", 0), ("other half", 1)):
        v = [
            spearmanr(h[0, k, j], h[1, k ^ other, j]).statistic
            for k in range(2)
            for j in range(h.shape[2])
        ]
        rows.append([label, "all", np.median(v), *np.percentile(v, [5, 95])])
    return pd.DataFrame(rows, columns=["sample", "model", "rank_correlation", "lo", "hi"])


if __name__ == "__main__":
    d = globals()[part]()
    d.to_csv(OUT / f"bias_{part}.csv", index=False, float_format="%.6g")
    print(part, len(d), "rows, published values reproduced")
