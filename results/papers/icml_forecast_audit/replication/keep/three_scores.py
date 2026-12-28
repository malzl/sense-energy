"""Study O (practice/PROTOCOL.md): the repeated fits against the stored ones, and the bias under three scores.

    python -Bu three_scores.py reproduce   # every repeated fit against the stored fit, exact comparison
    python -Bu three_scores.py domains     # three models on eight datasets, trained at the earlier origin or alternating
    python -Bu three_scores.py main        # main experiment on electricity, Chronos-Bolt Tiny, four schedules
    python -Bu three_scores.py report      # the predictions O1 to O5 against the tables

Scores: CRPS of the nine deciles as in the paper, twice the mean pinball loss of the deciles as issued, absolute error
of the median. Targets, cross-fitting, weights and intervals are those of practice/factors.py, whose functions are used
unchanged. The fitted models are the same under every score: the checkpoint is the one that the fit chose by its
validation CRPS (`chosen = fit`). A second set of rows chooses the checkpoint by the score itself (`chosen = score`).
Only aggregate tables are written.

Chronos-Bolt Tiny on five datasets was fitted again on the processor (keep/bolt_cpu.py, `device = cpu` in the score files). Those
are new fits with other random numbers for dropout: `reproduce` gives their distance from the first run, and `report` compares their
bias with the published one in place of the test for equality.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/practice"))
import factors as F  # noqa: E402  (sets the import path of the original summaries)

EXP = ROOT / "results/experiments/icml_comparison"
NEW, MAIN, OUT = EXP / "keep/domains", EXP / "keep/main", EXP / "keep/tables"
OLD = (EXP / "domains", EXP / "families")
SCORES = ("crps", "pinball", "median")
COLS = [
    "study",
    "src",
    "model",
    "trained",
    "score",
    "chosen",
    "runs",
    "metric",
    "value",
    "lo",
    "hi",
    "min_run",
    "max_run",
]


def stored(name):
    return next((d / name for d in OLD if (d / name).exists()), None)


def reproduce():
    """Exact comparison of every score that the repeated fits stored with the first run."""
    rows = []
    for new in sorted(NEW.glob("*.npz")):
        old = stored(new.name)
        with np.load(new) as a, np.load(old) as b:
            same = all(np.array_equal(a[k], b[k]) for k in ("cr", "future"))
            gap = max(float(np.abs(a[k].astype(float) - b[k]).max()) for k in ("cr", "future"))
            step = "best" not in a.files or int(a["best"]) == int(b["best"])
            device = str(a["device"]) if "device" in a.files else "gpu"
            # mean CRPS of the chosen checkpoint over the earlier targets and both origins, new fit against first run, in %
            pick = [f["cr"][int(f["best"])] if "best" in f.files else f["cr"] for f in (a, b)]
            mean = 100 * (pick[0].astype(float).mean() / pick[1].astype(float).mean() - 1)
        model, src = new.name.split("-")[:2]
        rows.append(
            ["domains", src, model, new.stem.endswith("base"), same, gap, step, device, mean]
        )
    for new in sorted((MAIN / "folds").glob("*.npz")):
        with np.load(new) as a, np.load(EXP / "recall/forecast_transfer/folds" / new.name) as b:
            same = all(np.array_equal(a[k], b[k]) for k in ("cr", "future"))
            gap = max(float(np.abs(a[k].astype(float) - b[k]).max()) for k in ("cr", "future"))
            step = int(a["at"]) == int(b["at"])
            mean = 100 * (a["cr"].astype(float).mean() / b["cr"].astype(float).mean() - 1)
        rows.append(
            ["main", new.name.split("-")[0], "bolt_tiny", False, same, gap, step, "gpu", mean]
        )
    cols = [
        "study",
        "src",
        "model",
        "pretrained",
        "identical",
        "largest_difference",
        "same_checkpoint",
        "device",
        "mean_difference_pct",
    ]
    d = pd.DataFrame(rows, columns=cols)
    for _, z in d[d.study == "domains"].groupby(
        ["src", "model"]
    ):  # pretrained scores carry no label: that of the fits of the case
        labels = set(z[~z.pretrained].device)
        assert len(labels) <= 1, z
        d.loc[z.index, "device"] = labels.pop() if labels else "gpu"
    d.to_csv(OUT / "reproduction.csv", index=False)
    g = d.groupby(["device", "study", "model", "src"]).agg(
        files=("identical", "size"),
        identical=("identical", "sum"),
        same_checkpoint=("same_checkpoint", "sum"),
        largest=("largest_difference", "max"),
        mean_gap=("mean_difference_pct", lambda v: v.abs().max()),
    )
    print(g.to_string())
    for device, z in d.groupby("device"):
        fits = z[~z.pretrained]
        print(
            f"{device}: files {len(z)}, identical {int(z.identical.sum())}, fits {len(fits)}, same checkpoint {int(fits.same_checkpoint.sum())},"
            f" mean CRPS within 1% in {int((fits.mean_difference_pct.abs() < 1).sum())}, largest {fits.mean_difference_pct.abs().max():.3f}%,"
            f" median {fits.mean_difference_pct.abs().median():.3f}%; pretrained largest {z[z.pretrained].mean_difference_pct.abs().max() if z.pretrained.any() else 0:.3f}%"
        )


def domains():
    import domain_scores as ds
    from dual_stats import boot
    from panels import SOURCES, fit, tr

    rows, missing, drift = [], [], 0.0
    for src in SOURCES:
        meta, _ = ds.stats(src)
        n = len(meta[0])
        for name in ds.MODELS:
            if len(list(NEW.glob(f"{name}-{src}-*-*-*.npz"))) != 40:
                missing.append((name, src))
                continue
            with np.load(NEW / "forecasts" / f"{name}-{src}-base.npz") as f:
                base = f["s"].astype(float)
            res = np.zeros((2, 2, 3, 4, n, 4))  # chosen, arm, score, repetition
            for r, i in np.ndindex(4, 5):
                train, val, test, _ = tr.split(n, r, i)
                for a, arm in enumerate(fit.ARMS):
                    with np.load(NEW / f"{name}-{src}-{r}-{i}-{arm}.npz") as f:
                        assert np.array_equal(f["val"], val)
                        cr, best = f["cr"].astype(float), int(f["best"])
                    with np.load(NEW / "forecasts" / f"{name}-{src}-{r}-{i}-{arm}.npz") as f:
                        s = np.concatenate([base[None], f["s"].astype(float)])
                    assert cr[:, val].mean((1, 2)).argmin() == best
                    np.testing.assert_allclose(s[..., 0], cr, rtol=2e-3, atol=2e-4)
                    drift = max(
                        drift, float(np.abs(s[..., 0].mean((1, 2)) / cr.mean((1, 2)) - 1).max())
                    )
                    s[..., 0] = cr  # the CRPS exactly as the fit stored it
                    for k in range(3):
                        own = s[..., k][:, val].mean((1, 2)).argmin()
                        for c, pick in enumerate((best, own)):
                            res[c, a, k, r, :, :2] += s[pick, :, :, k] * train[:, None] / 3
                            res[c, a, k, r, :, 2:] += s[pick, :, :, k] * test[:, None]
            for c, chosen in enumerate(("fit", "score")):
                for a, arm in enumerate(("early", "both")):
                    for k, score in enumerate(SCORES):
                        rows += [
                            [*row[:4], score, chosen, *row[8:]]
                            for row in F.table(
                                boot(res[c, a, k], meta),
                                ["domains", src, name, arm, "", "", 0, 0],
                                4,
                            )
                        ]
            print(name, src, flush=True)
    pd.DataFrame(rows, columns=COLS).to_csv(
        OUT / "scores_domains.csv", index=False, float_format="%.6g"
    )
    print(
        "missing",
        missing,
        "| largest relative difference of a mean CRPS recomputed from the stored deciles",
        f"{drift:.1e}",
    )


def main_experiment():
    import forecast_transfer as ft
    import issue_summary as s

    rows, name = [], dict(incumbent="early", midnight="late", uniform="random", native="windows")
    for src in ft.SOURCES:
        old = ft.ordered(src)
        g, d = old[3].repeat(2), old[4].ravel()
        n = len(g)
        for arm in name:
            fit, held = np.zeros((3, 4, n, 2)), np.zeros((3, 4, n, 2))
            for rep, i in np.ndindex(4, 5):
                train, _, test, _ = ft.design(n // 2, rep, i)
                t, h = train.repeat(2), test.repeat(2)
                stem = f"{src}-r{rep}-f{i}-{arm}.npz"
                with np.load(MAIN / "folds" / stem) as f:
                    cr = f["cr"].astype(float)
                    assert np.array_equal(f["train"], train) and np.array_equal(f["test"], test)
                with np.load(MAIN / "forecasts" / stem) as f:
                    cols = [int(np.flatnonzero(f["cutoffs"] == c)[0]) for c in (336, 351)]
                    x = f["s"].astype(float)[:, cols]
                np.testing.assert_allclose(x[..., 0], cr[:, cols], rtol=2e-5, atol=2e-6)
                x[..., 0] = cr[:, cols]
                for k in range(3):
                    fit[k, rep][t] += x[t, :, k] / 3
                    held[k, rep][h] += x[h, :, k]
            for k, score in enumerate(SCORES):
                z = s.estimators(np.concatenate([fit[k], held[k]], 2), g, d)
                rows += [
                    [*row[:4], score, "fit", *row[8:]]
                    for row in F.table(z, ["main", src, "bolt_tiny", name[arm], "", "", 0, 0], 4)
                ]
            print(src, arm, flush=True)
    pd.DataFrame(rows, columns=COLS).to_csv(
        OUT / "scores_main.csv", index=False, float_format="%.6g"
    )


def report():
    """The planned predictions against the tables, and the CRPS rows against the published table of all comparisons."""
    d = pd.read_csv(OUT / "scores_domains.csv")
    m = pd.read_csv(OUT / "scores_main.csv")
    pub = pd.read_csv(EXP / "practice/tables/factors.csv")
    b = d[d.metric == "bias"].set_index(["chosen", "score", "trained", "src", "model"]).sort_index()
    cases = b.loc["fit", "crps", "early"].index
    rep = pd.read_csv(OUT / "reproduction.csv")
    new = pd.MultiIndex.from_frame(
        rep[(rep.study == "domains") & (rep.device == "cpu")][["src", "model"]].drop_duplicates()
    )
    exact = cases.difference(new)
    p = pub[
        (pub.study == "domains") & (pub.setting == "selected") & (pub.axis == "origin")
    ].set_index(["trained", "src", "model"])
    for arm in ("early", "both"):
        got = b.loc["fit", "crps", arm].loc[exact]
        ref = p.loc[arm].loc[exact]
        for col, key in (("value", "bias"), ("lo", "bias_lo"), ("hi", "bias_hi")):
            np.testing.assert_allclose(got[col], ref[key], rtol=2e-5, atol=2e-5)
    print(
        f"{len(cases)} of 24 cases complete; {len(exact)} from repeated fits, whose CRPS bias and intervals equal the published ones"
    )
    if len(cases.intersection(new)):
        z = pd.concat(
            {
                arm: pd.concat(
                    [
                        b.loc["fit", "crps", arm].loc[cases.intersection(new)][
                            ["value", "lo", "hi"]
                        ],
                        p.loc[arm].loc[cases.intersection(new)][["bias", "bias_lo", "bias_hi"]],
                    ],
                    axis=1,
                )
                for arm in ("early", "both")
            }
        )
        z["inside_published_interval"] = (z.value >= z.bias_lo) & (z.value <= z.bias_hi)
        print(
            "new fits on the processor against the published bias under CRPS\n",
            z.round(2).to_string(),
        )
    for chosen in ("fit", "score"):
        print(f"\ncheckpoint chosen by the {chosen}")
        for score in SCORES:
            e, a = b.loc[chosen, score, "early"], b.loc[chosen, score, "both"]
            print(
                f"  {score:8s} positive {int((e.value > 0).sum())}, interval above zero {int((e.lo > 0).sum())}, median {e.value.median():.2f},"
                f" range {e.value.min():.2f} to {e.value.max():.2f}; alternating: median absolute {a.value.abs().median():.2f},"
                f" smaller in {int((a.value.abs() < e.value.abs()).sum())} of {len(e)}"
            )
    wide = b.loc["fit"].value.unstack(["trained", "score"]).round(2)
    print("\n", wide.to_string())
    lo = b.loc["fit"].lo.unstack(["trained", "score"])["early"].round(2)
    print("\nlower ends of the intervals, trained at the earlier origin\n", lo.to_string())
    q = m[m.metric.isin(["train", "held", "bias"])].pivot(
        index=["src", "trained", "score"], columns="metric", values=["value", "lo", "hi"]
    )
    q = pd.concat(
        {k: q[c, k] for k in ("train", "held", "bias") for c in ("value",)}
        | {"bias_lo": q["lo", "bias"], "bias_hi": q["hi", "bias"]},
        axis=1,
    )
    print("\nmain experiment\n", q.round(2).to_string())
    pm = pub[
        (pub.study == "main") & (pub.model == "bolt_tiny") & (pub.setting == "validated")
    ].set_index(["src", "trained"])
    for (src, trained, score), row in q.iterrows():
        if score == "crps" and (src, trained) in pm.index and trained != "random":
            np.testing.assert_allclose(
                [row.bias, row.bias_lo, row.bias_hi],
                pm.loc[(src, trained), ["bias", "bias_lo", "bias_hi"]].astype(float),
                rtol=2e-5,
                atol=2e-5,
            )
    print(
        "the CRPS rows of the main experiment equal the published ones (random origins come from another folder there)"
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dict(reproduce=reproduce, domains=domains, main=main_experiment, report=report)[sys.argv[1]]()
