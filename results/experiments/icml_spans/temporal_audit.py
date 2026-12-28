"""Cross-check the aggregate scores against validation choices and available labels.

This final pass does not train any models or rank test results. Without
arguments it audits all eight main tasks and the acute hospital subgroup.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TEMPORAL_TABLES", ROOT / "summaries"))
TASKS = (
    "nhs",
    "electricity",
    "redset",
    "fev_entsoe_15T",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
    "fev_redset_15T",
    "fev_redset_1H",
)
SEEDS = {413, 103, 1709}
MODELS = {
    "direct": ("value", "squared"),
    "nested": ("nested",),
    "separate": ("separate",),
    "alternative": ("alternative",),
}
COLS = [
    "nine",
    "duration",
    "gap",
    "four",
    "joint_0",
    "joint_5",
    "joint",
    "independent_costs",
    "optional_net",
    "incompatible",
]


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def choice(task, info):
    x = read("validation_choice_" + task)
    grid = read("validation_grid_" + task)
    assert len(x) == 4 and set(x.method) == set(MODELS)
    assert len(grid) == 725 and np.isfinite(grid.use).all()
    assert x.task.eq(task).all() and grid.task.eq(task).all()
    s = x.iloc[0]
    assert (s.training, s.validation, s.refit, s.before_test_gap) == (
        info.fit_rows,
        info.validation_rows,
        info.refit_rows,
        info.omitted_before_test,
    )
    assert s.refit + s.before_test_gap == info.cases
    assert s.training + s.validation + s.embargo == s.refit
    assert info.refit_too_late == 0
    keys = ["loss", "width", "floor", "epoch", "weight"]
    assert not grid.duplicated(keys + ["seed"]).any()
    assert np.ptp(grid[grid.weight.eq(0)].use) < 1e-8
    for row in x.itertuples():
        g = grid[grid.loss.isin(MODELS[row.method])]
        if row.method != "alternative":
            assert set(g.seed) == SEEDS
            assert g.groupby(keys).size().eq(3).all()
            assert set(g.epoch) == {5, 15, 30} and set(g.width) == {24, 48}
        assert set(g.weight) == {0, 0.25, 0.5, 0.75, 1}
        avg = g.groupby(keys).use.mean()
        np.testing.assert_allclose(
            [row.use, avg.loc[tuple(getattr(row, k) for k in keys)]], avg.max(), atol=1e-10, rtol=0
        )
    return x


def verify_roundtrip(z):
    nums = ["mean", "ref_mean", "diff", "low", "high"]
    assert np.isfinite(z[nums]).all().all() and (z.low <= z.high).all()
    np.testing.assert_allclose(z["mean"] - z.ref_mean, z["diff"], atol=1e-9, rtol=0)
    assert not z.duplicated(["method", "ref", "metric", "block_days"]).any()
    assert z.groupby(["method", "metric"])["mean"].agg(np.ptp).max() < 1e-9
    pair = z[z.ref != "zero"].set_index(["method", "ref", "metric", "block_days"])
    r = pair.swaplevel(0, 1)
    ix = r.index.intersection(pair.index)
    np.testing.assert_allclose(
        pair.loc[ix, ["diff", "low", "high"]].values,
        -r.loc[ix, ["diff", "high", "low"]].values,
        atol=1e-8,
        rtol=0,
    )


def verify_test(task, expected, seeds=None):
    tab = read("selected_" + task)
    assert set(tab.block_days) == ({5, 14} if task.startswith("fev_") else {14})
    verify_roundtrip(tab)
    key = tab[tab.block_days.eq(14)]
    assert key.N.eq(expected).all()
    levels = key.drop_duplicates(["method", "metric"]).pivot(
        index="method", columns="metric", values="mean"
    )
    assert set(MODELS).issubset(levels.index)
    if task in ("nhs", "nhs_acute"):
        assert (
            not levels.loc[
                "rank_choice", ["four", "nine", "gap", "duration", "joint", "joint_0", "joint_5"]
            ]
            .isna()
            .any()
        )
    if task in ("electricity", "redset"):
        assert "transfer" in levels.index
    if not task.startswith("fev_"):
        assert "fixed" in levels.index and levels.loc["nested", "incompatible"] == 0
        if task != "redset":
            assert (
                levels.loc["threshold", "joint_0"]
                >= levels.loc["any_uniform", "joint_0"]
                >= levels.loc["hindsight", "joint_0"]
            )
    for name in ("history", "nested", "direct", "separate", "alternative"):
        u = levels.loc[name]
        for c in (0, 5, 10, 15, 20):
            np.testing.assert_allclose(
                sum(u[k + "_" + str(c)] for k in ("short", "long", "decline")),
                100,
                atol=1e-8,
                rtol=0,
            )
        np.testing.assert_allclose(u.joint - u.four_cost_average, u.gain_four, atol=1e-8, rtol=0)
        if "optional_net" in levels:
            np.testing.assert_allclose(
                u.optional_location + u.optional_error, u.optional_regret, atol=1e-8, rtol=0
            )
    if seeds is not None:
        assert len(seeds) == 9
        for name, g in seeds.groupby("method"):
            assert set(g.seed) == SEEDS
            for metric in set(COLS) & set(g.columns):
                if pd.notna(levels.loc[name, metric]):
                    np.testing.assert_allclose(
                        levels.loc[name, metric], g[metric].mean(), atol=1e-7, rtol=0
                    )
    return levels.reindex(columns=COLS).reset_index().assign(task=task, cases=expected)


def main(tasks):
    panel = read("validated_panels").set_index(["domain", "phase"])
    all_tables = []
    for task in tasks:
        a, b = [panel.loc[(task, s)] for s in ("train", "test")]
        assert a.cases == a.exact_rows and b.cases == b.exact_rows
        assert b.checked_cached_histories == b.cases * 2 and b.max_absolute_error < 2e-6
        choice(task, a)
        tbl = verify_test(task, b.cases, read("selected_seeds_" + task))
        all_tables.append(tbl)
        if task == "nhs":
            all_tables.append(verify_test("nhs_acute", 3043))
        print(task, int(a.refit_rows), "refit,", b.cases, "test. Verified.", flush=True)
    if set(tasks) == set(TASKS):
        assert len(tasks) == 8
        assert sum(panel.loc[(t, "test"), "cases"] for t in TASKS) == 49138
        assert sum(panel.loc[(t, "train"), "refit_rows"] for t in TASKS) == 59226
        for task, n in (("nhs", 1540), ("electricity", 1280), ("redset", 1866)):
            paths = read("selected_paths_" + task)
            assert paths.N.eq(n).all()
            verify_roundtrip(paths)
            specialists = read("temporal_specialists_test_" + task)
            assert specialists.N.eq(panel.loc[(task, "test"), "cases"]).all()
            subset = read("sample_efficiency_" + task)
            for fraction, g in subset.groupby("fraction"):
                assert g.profiles.eq(
                    panel.loc[(task, "train"), "refit_rows"] * fraction // 100
                ).all()
        df = pd.concat(all_tables, ignore_index=True)
        df[["task", "cases", "method", *COLS]].to_csv(OUT / "selected_overview.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tasks", nargs="*")
    main(ap.parse_args().tasks or TASKS)
