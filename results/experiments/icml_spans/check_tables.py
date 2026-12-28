"""Verify every manuscript table entry against the aggregate CSV files."""

import sys
from pathlib import Path

import pandas as pd
from benchmark_tables import DECIMALS, compute

base = Path(__file__).resolve().parent
inputs = base / "summaries"
traj = base.parent / "icml_trajectories"
paper = Path(sys.argv[1]) if len(sys.argv) > 1 else base.parents[1] / "papers" / "icml_peak_spans"
source = "\n".join((paper / f).read_text() for f in ["main.tex", "supplements.tex"])


def parse(key):
    body = (
        source.split(r"\label{tab:" + key + "}", 1)[1]
        .split(r"\bottomrule", 1)[0]
        .split(r"\midrule", 1)[1]
    )
    result = []
    for line in body.splitlines():
        if "&" in line:
            result.append(
                [
                    value.strip()
                    for value in line.split("&")[1:]
                    if value.strip() and value.strip() != r"\\"
                ]
            )
    return [[x.removesuffix(r"\\").strip().strip("$") for x in row] for row in result]


def table(file, ref):
    a = pd.read_csv(file)
    return a[a.ref == ref].pivot(index="method", columns="metric", values="mean")


def three(t, how):
    return [
        t.loc[name, k]
        for name, k in zip(
            ([how] * 3 if isinstance(how, str) else how), ["duration", "gap", "nine"], strict=True
        )
    ]


def verify(name, pred, decimals):
    actual = parse(name)
    count = 0
    for i, (row, expect) in enumerate(zip(actual, pred, strict=True)):
        for j, (found, number, dp) in enumerate(zip(row, expect, decimals, strict=True)):
            wanted = "---" if pd.isna(number) else f"{number:.{dp}f}"
            assert wanted == found, (name, i, j, found, wanted, number)
            count += int(wanted != "---")
    print(name, count, "numbers verified")


domains = ["nhs", "electricity", "redset"]
t = [table(inputs / f"{d}_{d}_100_413-103-1709.csv", "history") for d in domains]
for key, data in compute().items():
    verify(key, [v for _, v in data], DECIMALS[key])
for key, methods in [
    (
        "scores",
        [
            "history",
            "nested",
            ["length_mix", "survival_mix", "value_mix"],
            "separate_mix",
            "nested_mix",
        ],
    ),
    ("alone", ["length", "survival", "value", "separate", "nested"]),
]:
    verify(key, [sum([three(a, m) for a in t], []) for m in methods], [3, 3, 2] * 3)
paths = [table(traj / f"{d}.csv", "nested_three_half") for d in ["pathfm", "electricity", "redset"]]
verify(
    "paths",
    [three(a, m) for a in paths for m in ["pathfm_half", "pathfm_ranks_half", "nested_three_half"]],
    [3, 3, 2],
)
a = table(traj / "dependence.csv", "nested_three_half")
x = []
for m in [
    "independent",
    "gaussian",
    "levels",
    "weekday",
    "whole_day",
    "levels_half",
    "weekday_half",
    "nested_three_half",
]:
    row = list(a.loc[m, ["duration", "gap", "gap_exact", "nine"]])
    if m == "nested_three_half":
        row[2] = None
    x.append(row)
verify("deps", x, [3, 3, 3, 2])
optional = [table(inputs / f"{d}_optional.csv", "history") for d in domains]
verify(
    "cost",
    [
        list(a.loc[m, ["net", "location", "error", "optimism"]])
        for a in optional
        for m in ["history", "value_mix", "separate_mix", "nested_mix"]
    ],
    [2] * 4,
)


def budget_table(sample):
    return pd.read_csv(inputs / f"{sample}.csv").pivot(
        index="method", columns="metric", values="mean"
    )


panels = [
    budget_table(d)
    for d in (
        "nhs_budget_full",
        "nhs_budget_acute",
        "electricity_budget_full",
        "redset_budget_full",
    )
]
verify(
    "clinicalbudget",
    [
        list(panels[0].loc[m, ["two_0", "four_0", "joint_0", "joint_5"]])
        for m in ["history", "value_mix", "separate_mix", "nested_mix"]
    ],
    [2] * 4,
)
duration = []
full = []
for data in panels:
    v = data.loc["nested_mix"]
    duration.append(
        [
            v.two,
            v.four,
            v.joint - v.gain_previous,
            v.joint - v.gain_site,
            v.joint,
            v.independent_costs,
        ]
    )
    full.append(
        [
            data.loc[m, "joint"]
            for m in [
                "timing_then_value",
                "history",
                "value_mix",
                "survival_mix",
                "separate_mix",
                "nested_mix",
                "hindsight",
            ]
        ]
    )
verify("durationbudget", duration, [3] * 6)
verify("budgetfull", full, [3] * 7)
matched = []
for domain in domains:
    name = domain + "_budget_matched"
    scores = budget_table(name)
    sizes = pd.read_csv(inputs / (name + ".csv")).N.unique()
    matched.append(
        [sizes.item()]
        + [
            scores.loc[m, "joint"]
            for m in [
                "history",
                "value_mix",
                "separate_mix",
                "nested_mix",
                "pathfm_mix",
                "pathfm_ranks_mix",
            ]
        ]
    )
verify("budgetmatched", matched, [0] + [3] * 6)
native = []
for domain in [
    "fev_entsoe_15T",
    "fev_solar_with_weather_15T",
    "fev_solar_with_weather_1H",
    "fev_redset_15T",
    "fev_redset_1H",
]:
    data = budget_table(domain + "_budget_full")
    native.append(
        [data.loc[m, "joint"] for m in ["permuted", "history", "value_mix", "nested_mix"]]
        + [data.loc["nested_mix", "short_0"]]
    )
verify("budgetfev", native, [3] * 4 + [1])
