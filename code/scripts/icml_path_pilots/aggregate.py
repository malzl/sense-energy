"""Reproduce the aggregate comparisons without exporting case-level scores."""

import argparse
import re

import numpy as np
import pandas as pd
from evaluate import SCORES
from panel import RESULT, sources

OUT = RESULT / "summary"
OFF = ["es", "vs05", "des", "cumsum_crps", "max_crps", "fpt_crps"]
ENGINES = ["base", "chronos2", "timestral"]
NBOOT = 3999


def key(model, name):
    return str(model) + "." + str(name)


def files(src, model):
    return {f.stem: pd.read_parquet(f) for f in sorted((SCORES / src / model).glob("*.parquet"))}


def clinical(src):
    scores = {}
    for model in ENGINES:
        for name, f in files(src, model).items():
            scores[key(model, name)] = f
    if src == "sense_full":
        for name, f in files(src, "decisions").items():
            k = key("base", name)
            if k not in scores:
                scores[k] = f
            else:
                pd.testing.assert_frame_equal(
                    scores[k][["trust", "block", "j"]], f[["trust", "block", "j"]]
                )
                scores[k] = scores[k].assign(reduction=f.reduction, perfect=f.perfect)
    sample = scores["base.pathfm"]
    n = len(sample)
    assert n == (18535 if src == "sense_full" else 2048)
    block, trust, j = map(sample.__getitem__, ["block", "trust", "j"])
    assert trust.nunique() == 18 and j.nunique() == 77
    # Matched site means, Bayesian bootstrap over trusts and common 14-day periods.
    rng = np.random.default_rng(116)
    nt, nb = trust.max() + 1, block.max() + 1
    wt = rng.exponential(size=(NBOOT, nt))
    wb = rng.exponential(size=(NBOOT, nb))
    weight = (wt[:, :, None] * wb[:, None, :]).reshape(NBOOT, -1)
    group = trust * nb + block
    factors = 1 / np.bincount(j)[j]
    weight /= (weight @ np.bincount(group, weights=factors, minlength=nt * nb))[:, None]
    point, draws, sites = {}, {}, {}
    for k, s in scores.items():
        pd.testing.assert_frame_equal(s[["trust", "block", "j"]], sample[["trust", "block", "j"]])
        data = s.drop(columns=["block", "trust", "j", "window"], errors="ignore")
        means = data.groupby(j).mean()
        sites[k] = means
        point[k] = means.mean()
        A = data.mul(factors, axis=0).groupby(group).sum().reindex(np.arange(nt * nb), fill_value=0)
        draws[k] = pd.DataFrame(weight @ A.to_numpy(), columns=A.columns)
        if "reduction" in data:
            point[k]["capture"] = 100 * point[k].reduction / point[k].perfect
            draws[k]["capture"] = 100 * draws[k].reduction / draws[k].perfect
            sites[k]["capture"] = 100 * sites[k].reduction / sites[k].perfect
    p = pd.DataFrame(point).T
    p.to_csv(OUT / (src + ".csv"))
    rows = []
    for k, ref in ((a, b) for a in scores for b in scores if a != b):
        common = draws[k].columns.intersection(draws[ref].columns)
        keep = [
            x for x in common if x not in ("perfect", "reduction") and not x.endswith("_coverage")
        ]
        if not keep:
            continue

        def gains(a, b, keep=keep):
            g = (1 - a[keep] / b[keep]) * 100
            if "capture" in keep:
                g["capture"] = a["capture"] - b["capture"]
            return g

        g = gains(point[k], point[ref])
        q = np.percentile(gains(draws[k], draws[ref]), [2.5, 97.5], axis=0)
        wins = (gains(sites[k], sites[ref]) > 0).sum()
        for i, col in enumerate(keep):
            rows.append([k, ref, col, g[col], q[0, i], q[1, i], wins[col]])
    pd.DataFrame(rows, columns=["method", "ref", "metric", "gain", "lo", "hi", "wins"]).to_csv(
        OUT / (src + "_paired.csv"), index=False
    )


def public():
    path = RESULT / "pathfm"
    d = pd.concat(
        [
            pd.read_csv(path / "public_official.csv").assign(method="pathfm", model="base"),
            *[
                pd.read_csv(path / ("public_" + g + ".csv"))
                for g in ("alternatives", "controls", "projection")
            ],
        ]
    )
    d["method"] = d.method.replace(
        {"projected_chain": "projection", "projected_chain_increment": "projection_increment"}
    )
    d["name"] = d.model + "." + d.method
    d = d.set_index(["name", "source"])[OFF]
    assert d.index.is_unique and (d > 0).all().all()
    rows = {}
    for src in sources()[1:]:
        for model in ENGINES:
            for name, x in files(src, model).items():
                rows[key(model, name), src] = x.groupby("window").mean().mean()
    extra = pd.DataFrame(rows).T
    extra.index.names = d.index.names
    # Recheck the public scorer independently before comparing extra targets.
    ref = extra.loc[d.index, ["total", "peak", "passage"]]
    np.testing.assert_allclose(ref, d[OFF[3:]], atol=2e-6, rtol=3e-6)
    d = d.join(extra, how="outer")
    d["six"] = np.exp(np.log(d[OFF]).mean(axis=1, skipna=False))
    d["three"] = np.exp(np.log(d[OFF[:3]]).mean(axis=1, skipna=False))
    d.to_csv(OUT / "public.csv")
    group = np.array([re.sub(r"_\d+[A-Z]$", "", s.split("__")[0]) for s in sorted(sources()[1:])])
    groups, ids = np.unique(group, return_inverse=True)
    assert len(groups) == 17
    keep = ~np.isin(group, ["SZ_TAXI", "LOOP_SEATTLE", "solar"])
    assert keep.sum() == 24
    rng = np.random.default_rng(90551)
    w = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), NBOOT)[:, ids]
    w = w / w.sum(1, keepdims=True)
    rows = []
    by = {name: g.droplevel(0).sort_index() for name, g in d.groupby(level=0)}
    for k, g in by.items():
        assert list(g.index) == sorted(sources()[1:])
        for r, v in by.items():
            if k == r:
                continue
            cols = [
                col
                for col in [
                    "six",
                    "three",
                    "peak",
                    "total",
                    "passage",
                    "step",
                    "ramp",
                    "time",
                    "es",
                    "vs05",
                    "des",
                ]
                if not g[col].isna().any() and not v[col].isna().any()
            ]
            if not cols:
                continue
            a = np.log(g[cols] / v[cols])
            assert np.isfinite(a.to_numpy()).all()

            def gains(x):
                return 100 * (1 - np.exp(x))

            c = np.percentile(gains(w @ a.to_numpy()), [2.5, 97.5], axis=0)
            for i, col in enumerate(cols):
                x = a[col]
                rows.append(
                    [
                        k,
                        r,
                        col,
                        gains(x.mean()),
                        *c[:, i],
                        int((x < 0).sum()),
                        gains(x.median()),
                        gains(x[keep].mean()),
                        gains(x.groupby(group).mean().mean()),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "method",
            "ref",
            "metric",
            "gain",
            "lo",
            "hi",
            "wins",
            "median",
            "sensitivity",
            "equal_source",
        ],
    ).to_csv(OUT / "public_paired.csv", index=False)


def synthetic():
    d = pd.concat({k: g.groupby("window").mean() for k, g in files("synthetic", "base").items()})
    d.to_csv(OUT / "synthetic.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["public", "sense", "synthetic", "sense_full"])
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    for task in args.tasks:
        if task.startswith("sense"):
            clinical(task)
        elif task == "public":
            public()
        else:
            synthetic()
        print(task, flush=True)
