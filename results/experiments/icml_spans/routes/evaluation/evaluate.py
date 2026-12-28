"""Trajectory scores and decisions on unchanged cases. Run from the project root."""

import argparse
import ctypes as ct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
S = BASE.parents[1]
sys.path.insert(0, str(S))
sys.path.insert(1, str(BASE.parent / "coverage"))
OUT = BASE / "tables"
OUT.mkdir(exist_ok=True)
from budget_paths import clinical_alternatives, path_inputs  # noqa: E402
from data import LOCAL, load  # noqa: E402
from temporal_test import comparisons  # noqa: E402

COLS = [
    "energy",
    "variogram",
    "span_brier",
    "zero_support",
    "uncovered_mass",
    "log_001",
    "log_01",
    "log_05",
    "gap_all",
    "gap_four",
    "value_mse",
    "nine",
    "joint",
]
NATIVE = [
    "fev_entsoe_15T",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
    "fev_redset_15T",
    "fev_redset_1H",
]
FULL = ["nhs", "electricity", "redset"]
vec = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
sc = ct.CDLL(str(BASE / "scores.so")).score
sc.argtypes = [ct.c_int] * 3 + [vec] * 3
sc.restype = ct.c_int


def calc(x, y):
    n, m, t = x.shape
    assert y.shape == (n, t)
    assert np.isfinite(x).all() and np.isfinite(y).all() and min(y.min(), x.min()) >= 0
    z = np.empty((n, len(COLS)))
    assert (
        sc(n, m, t, np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(y, dtype=float), z)
        == 0
    )
    assert np.isfinite(z).all() and np.min(z[:, :11]) >= -1e-10
    return dict(zip(COLS, z.T, strict=True))


def group(a, j):
    return pd.Series(a).groupby(j).mean().mean()


def run(name, archive, jobs):
    d = name.removesuffix("_matched")
    matched = d != name
    extra = d not in NATIVE + FULL
    if extra:
        from extra import panel

        meta, y, base = panel(d)
    else:
        meta = pd.read_csv(LOCAL / d / "test/index.csv")
        y = load(d, "test", "y")
        base = load(d, "test", "daily")
    forecasts = {}
    if matched:
        ix, raw = path_inputs(d, archive)
        meta = meta.iloc[ix].reset_index(drop=True)
        y, base = y[ix], base[ix]
        forecasts.update(raw)
    if d == "nhs" and not matched:
        forecasts["levels"] = load(d, "test", "alt")
        forecasts.update(clinical_alternatives())
    forecasts["history"] = base
    margins = np.sort(base, axis=1)
    forecasts["sorted"] = margins
    n, m, t = base.shape
    assert m == 28 and y.shape == (n, t)
    starts = meta.j.to_numpy()
    print(name, n, m, t, flush=True)
    from time import monotonic

    start = monotonic()

    def work(item):
        key, v = item
        if key.startswith("shuffle_"):
            v = np.random.default_rng(int(key[8:])).permuted(base, axis=1)
        if key != "pathfm":
            np.testing.assert_array_equal(np.sort(v, axis=1), margins)
        z = calc(v, y)
        print(
            name, key, round(group(z["nine"], starts), 6), round(monotonic() - start, 1), flush=True
        )
        return key, z

    # Native tasks use exactly the ten permutations from the original experiment.
    items = list(forecasts.items()) + [(f"shuffle_{i}", None) for i in range(10)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        scores = dict(pool.map(work, items))
    seeds = pd.DataFrame(
        [
            dict(
                task=name,
                seed=i,
                **{k: group(a, starts) for k, a in scores["shuffle_" + str(i)].items()},
            )
            for i in range(10)
        ]
    )
    scores["shuffled"] = {
        k: np.mean([scores["shuffle_" + str(i)][k] for i in range(10)], axis=0) for k in COLS
    }
    for i in range(10):
        scores.pop("shuffle_" + str(i))
    if not extra:
        if matched:
            chk = pd.read_csv(S / "summaries" / f"selected_paths_{d}.csv")
        else:
            chk = pd.read_csv(S / "summaries" / f"selected_{d}.csv").query("block_days==14")
        chk = chk.query('ref=="history"').set_index(["method", "metric"])
        for key in ("history", "pathfm", "pathfm_ranks") if matched else ("history",):
            for m1, m2 in [("nine", "nine"), ("gap_four", "gap"), ("joint", "joint")]:
                np.testing.assert_allclose(
                    group(scores[key][m1], starts), chk.loc[(key, m2), "mean"], atol=1e-7, rtol=0
                )
        if d in NATIVE:
            old = pd.read_csv(S / "summaries" / f"{d}_marginals.csv")
            np.testing.assert_allclose(
                seeds.nine, old.query('method=="permuted"').nine, atol=1e-8, rtol=0
            )
            np.testing.assert_allclose(
                seeds.gap_four, old.query('method=="permuted"').gap, atol=1e-8, rtol=0
            )
        if d == "nhs" and not matched:
            old = (
                pd.read_csv(S / "summaries" / "selected_dependence.csv")
                .query('metric=="nine"')
                .set_index("method")
            )
            for k in ("levels", "weekday", "independent", "gaussian"):
                np.testing.assert_allclose(
                    group(scores[k]["nine"], starts), old.loc[k, "mean"], atol=1e-8, rtol=0
                )
    # Generate every pair, using identical time and cluster draws for every loss.
    tables = []
    for block in (14, 5):
        cases = meta.assign(b=meta.day.to_numpy() // block) if block == 5 else meta
        for key in scores:
            z = {
                "history": scores[key],
                **{"compare_" + k: v for k, v in scores.items() if k != key},
            }
            diff = comparisons(name, cases, z, block)
            diff = diff[diff.method.str.startswith("compare_")].copy()
            diff["method"] = diff.method.str.removeprefix("compare_")
            diff["ref"] = key
            diff["dates"] = meta.day.nunique()
            tables.append(diff)
    result = pd.concat(tables, ignore_index=True)
    assert len(result) == 2 * len(scores) * (len(scores) - 1) * len(COLS)
    assert not result.duplicated(["block_days", "method", "ref", "metric"]).any()
    assert result.groupby(["method", "metric"])["mean"].agg(np.ptp).max() < 1e-8
    seeds.to_csv(OUT / f"shuffle_{name}.csv", index=False)
    result.to_csv(OUT / f"pairs_{name}.csv", index=False)
    print(name, "verified", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--paths", type=Path)
    ap.add_argument("--jobs", type=int, default=5)
    opts = ap.parse_args()
    for task in opts.tasks:
        run(task, opts.paths, opts.jobs)
