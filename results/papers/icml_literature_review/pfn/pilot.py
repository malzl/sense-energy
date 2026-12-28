"""Exploratory evaluation of synthetic training and data-based reconciliation.
All saved files are aggregates. The per-task table covers only public datasets.
"""

import re
import time

import groups
import hospital
import numpy as np
import pandas as pd
import public
import torch
from prior import HERE, synthetic
from reconcile import evaluate, models, neural, simple


def streams():
    for src, func in [("Public time", public.batches), ("Public groups", groups.batches)]:
        for name, f, y, s in func():
            family = re.sub(r"_\d+[A-Z]+(_B[1-4])?$", "", name.split("__")[0])
            yield src, name, family, f, y, s
            if src == "Public time":
                # Four completed non-overlapping past blocks for the same targets.
                idx = np.r_[31 - np.arange(3, -1, -1) * (f.shape[-1] - 1), 32]
                yield "Public spaced", name, family, f[:, idx], y[:, idx], s
    yield from hospital.batches()


def assess(nets, prob_nets):
    rows = []
    for src, k, g, f, y, s in streams():
        delta = f[:, -1, 0] - f[:, -1, 1:].sum(-1)
        rel = np.abs(delta) / s[:, 0]
        for n in [4] if src == "Public spaced" else [4, 8, 16, 32]:
            for method, measures in evaluate(f, y, s, n, nets, prob_nets):
                row = dict(
                    source=src,
                    task=k,
                    group=g,
                    cases=len(f),
                    p=f.shape[2],
                    history=n,
                    method=method,
                    discrepancy=rel.mean(),
                    maximum=float(rel.max()),
                )
                for metric, loss in measures.items():
                    x = loss.mean(0)
                    assert np.isfinite(x).all() and (x >= -1.0e-9).all()
                    row[metric] = x.mean()
                    if metric == "crps":
                        row["total"] = x[0]
                        row["children"] = x[1]
                rows.append(row)
    data = pd.DataFrame(rows)
    # Balanced replacement experiment. Average the losses of the same trust-days
    # in both orientations, with the same method for each orientation.
    alt = data[data.source.isin(["Seasonal total", "Seasonal sites"])].copy()
    avg = alt.groupby(["task", "group", "history", "method"], as_index=False).mean(
        numeric_only=True
    )
    avg["source"] = "Mixed providers"
    data = pd.concat([data, avg], ignore_index=True)
    data[data.source.str.startswith("Public")].to_csv(
        HERE / "public_scores.csv", index=False, float_format="%.9g"
    )
    return data


def summary(data):
    rows = []
    over = []
    rng = np.random.default_rng(44)
    for (src, n), df in data.groupby(["source", "history"]):
        for k, r in df.groupby("task"):
            assert r["group"].nunique() == 1
        groups = df.groupby("task").group.first()
        ids = pd.factorize(groups)[0]
        weights = rng.exponential(size=(3999, ids.max() + 1))[:, ids]
        weights /= weights.sum(1, keepdims=True)
        for metric in ["crps", "mae", "mse", "fixed", "total", "children"]:
            table = df.pivot(index="task", columns="method", values=metric)
            assert (table > 0).all().all(), (src, metric, table.min())
            losses = np.log(table)
            assert (losses.index == groups.index).all()
            ms = [
                k
                for k in table
                if k != "Unreconciled" and not k.startswith(("Seed", "Prior", "CRPS"))
            ]
            best = losses[ms].mean(0).idxmin()
            lower = losses[ms].min(axis=1)
            losses["Hindsight"] = lower
            losses["Best fixed"] = losses[best]
            row = dict(
                source=src,
                history=n,
                tasks=len(groups),
                families=groups.nunique(),
                cases=int(df[df.method == "Prior"].cases.sum()),
                metric=metric,
                best=best,
                discrepancy_pct=100 * df[df.method == "Prior"].discrepancy.mean(),
            )
            over.append(
                dict(
                    **row,
                    prior_gain=100 * (1 - np.exp((losses.Prior - losses[best]).mean())),
                    hindsight_gain=100 * (1 - np.exp((lower - losses[best]).mean())),
                )
            )
            diff = losses.sub(losses.Prior, axis=0)
            probdiff = losses.sub(losses["CRPS model"], axis=0)
            probci = np.percentile(
                100 * (1 - np.exp(-weights @ probdiff.to_numpy())), [2.5, 97.5], axis=0
            )
            probgain = 100 * (1 - np.exp(-probdiff.mean()))
            # Positive numbers favour the synthetic estimator against the comparison rule.
            gain = 100 * (1 - np.exp(-diff.mean()))
            ci = np.percentile(100 * (1 - np.exp(-weights @ diff.to_numpy())), [2.5, 97.5], axis=0)
            for i, method in enumerate(diff):
                rows.append(
                    dict(
                        **row,
                        comparison=method,
                        reduction=gain[method],
                        lo=ci[0, i],
                        hi=ci[1, i],
                        wins=int((diff[method] > 0).sum()),
                        crps_model_reduction=probgain[method],
                        crps_lo=probci[0, i],
                        crps_hi=probci[1, i],
                        crps_wins=int((probdiff[method] > 0).sum()),
                        relative_to_BU=100 * np.exp((losses[method] - losses["Bottom up"]).mean()),
                    )
                )
    results = pd.DataFrame(rows)
    results.to_csv(HERE / "results.csv", index=False, float_format="%.8f")
    overview = pd.DataFrame(over)
    overview.to_csv(HERE / "overview.csv", index=False, float_format="%.8f")
    print(overview[overview.metric == "crps"].round(3).to_string(index=False), flush=True)


def simulate(nets):
    torch.manual_seed(899)
    rows = []
    for mode in ["mixed", "common", "independent"]:
        for p in [5, 17, 49]:
            for n in [4, 8, 16, 32]:
                u, oracle, rel = synthetic(768, n, p, mode)
                u, oracle, rel = [v.double().numpy() for v in [u, oracle, rel]]
                a = simple(u)
                a["Prior"] = neural(u, nets).mean(0)
                for method, w in a.items():
                    regret = (oracle - w) ** 2 * rel
                    value = (regret[:, 0] + regret[:, 1:].mean(-1)) * 0.5
                    rows.append(
                        dict(
                            mode=mode,
                            history=n,
                            nodes=p,
                            method=method,
                            excess_mse=value.mean(),
                            median=np.median(value),
                            p90=np.quantile(value, 0.9),
                        )
                    )
    pd.DataFrame(rows).to_csv(HERE / "synthetic.csv", index=False, float_format="%.9g")


def verify(nets):
    rng = np.random.default_rng(14)
    for p in [3, 9, 52, 100]:
        x = rng.normal(size=(12, 32, p))
        # Confirm equivalence to the matrix projection, also with rank-deficient moments.
        a = simple(x)["Moment"]
        cov = x.transpose(0, 2, 1) @ x
        np.testing.assert_allclose(a, cov.sum(-1) / cov.sum((1, 2))[:, None], atol=1.0e-10)
        if p < 32:
            # Standard MinT projection S(S'W^-1 S)^-1 S'W^-1 in signed coordinates.
            S = np.vstack([-np.ones(p - 1), np.eye(p - 1)])
            tmp = S.T @ np.linalg.inv(cov)
            np.testing.assert_allclose(
                np.eye(p)[None] - a[:, :, None], S @ np.linalg.solve(tmp @ S, tmp), atol=1.0e-10
            )
        idx = np.r_[0, rng.permutation(p - 1) + 1]
        np.testing.assert_allclose(
            neural(x, nets)[:, :, idx], neural(x[:, :, idx] * 2, nets), atol=2.0e-5
        )
        np.testing.assert_allclose(neural(x, nets).sum(-1), 1.0, atol=2.0e-6)
    print("Projection and invariance checks passed", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    nets = models()
    print("Parameters per seed", sum(p.numel() for p in nets[0].parameters()), flush=True)
    verify(nets)
    start = time.monotonic()
    simulate(nets)
    print("Synthetic checks complete", round(time.monotonic() - start, 1), flush=True)
    summary(assess(nets, models(prob=True)))
    print("Done", round(time.monotonic() - start, 1), flush=True)
