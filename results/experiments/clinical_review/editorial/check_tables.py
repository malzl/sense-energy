"""Audit the main display tables and the matched six-hospital experiment using aggregates."""

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent / "revision"
DRAFT = HERE / "draft"


def rows(name):
    with name.open(newline="") as f:
        return list(csv.DictReader(f))


def block(source, key):
    body = source.split(r"\label{tab:" + key + "}", 1)[1].split(r"\midrule", 1)[1]
    result = []
    for line in body.split(r"\bottomrule")[0].splitlines():
        if "&" in line:
            line = line.replace("$-$", "-").replace(",", "").split("&", 1)[1].strip()
            result.append(re.findall(r"--|-?\d+(?:\.\d+)?", line))
    return result


def compare(actual, expected):
    assert len(actual) == len(expected)
    for found, wanted in zip(actual, expected, strict=True):
        assert found == wanted, (found, wanted)
    return sum(len(x) for x in actual)


def fmt(v):
    return f"{float(v):.2f}"


def run():
    doc = (DRAFT / "main.tex").read_text()
    counts = json.loads((REV / "counts.json").read_text())
    for name in ("site_half_hours", "excluding_clock_dates"):
        assert f"{counts[name]:,}" in doc
    table = []
    index = {
        (r["model"], int(r["lead"])): r for r in rows(REV / "half_hour.csv") if r["group"] == "all"
    }
    models = """last_reading weekly_persistence weekly_analogue sarima kde_holiday
    lgb_meter lgb_long lgb_long_refit large_c32768_none large_c32768_flag
    nn_calendar nn_weather tree lgb_long_temp_refit large_c32768_tempclim native13 native103"""
    for name in models.split():
        record = index[name, 1]
        entries = [
            fmt(index[name, lead]["crps"]) if (name, lead) in index else "--"
            for lead in (1, 2, 7, 14)
        ]
        table.append(entries + [fmt(record[k]) for k in ("ae", "coverage_pooled", "width80")])
    n = compare(block(doc, "benchmark"), table)

    index = {
        r["model"]: r
        for r in rows(REV / "peaks.csv")
        if r["group"] == "all sites" and r["sample"] == "all"
    }
    names = [
        "chronos_daily",
        "direct_lightgbm_refit",
        "historical_refit",
        "13 levels x 28",
        "full x 28",
        "13 levels x 560",
        "full x 560",
        "q_normal_shared",
        "native maximum",
    ]
    table = [
        [fmt(index[name][k]) for k in ("crps13", "mae", "coverage", "width")] for name in names
    ]
    n += compare(block(doc, "temperature"), table)
    groups = ["all", "Oct-Mar", "cold day", "cold morning", "hot afternoon", "high peak"]
    index = {
        (r["sample"], r["rule"]): r
        for r in rows(REV / "schedules.csv")
        if r["group"] == "acute" and r["period"] == "Test"
    }
    pairs = {
        r["sample"]: r
        for r in rows(REV / "comparisons.csv")
        if r["group"] == "acute"
        and r["period"] == "Test"
        and r["model"] == "fresh Chronos"
        and r["reference"] == "fixed hospital"
        and r["metric"] == "reduction"
    }
    table = []
    for name in groups:
        r = pairs[name]
        fields = [r["records"], r["blocks"]]
        for k in ("capture", "reduction"):
            fields += [fmt(index[name, rule][k]) for rule in ("fixed hospital", "fresh Chronos")]
        fields.extend(fmt(r[k]) for k in ("delta", "lo", "hi") if r[k])
        table.append(fields)
    n += compare(block(doc, "window"), table)
    print(f"Verified {n} numbers and missing-value marks across the three main tables")
    summary = rows(DRAFT / "supplementary_data_2.csv")
    v = {(r["model"], r["outcome"]): float(r["estimate"]) for r in summary}
    ordered = {
        r["rule"]: r
        for r in rows(REV / "chronological.csv")
        if (r["scenario"], r["group"], r["sample"]) == ("joint", "acute", "all")
    }
    for model in ["Chronos", "analogue", "refitted tree"]:
        for outcome, key in [
            ("reduction_pct", "reduction"),
            ("reduction_kw", "saved_kw"),
            ("increase_pct", "worse"),
        ]:
            assert abs(v[model, outcome] - float(ordered[model][key])) < 1e-6
    for r in summary:
        assert (r["records"], r["dates"], r["hospitals"], r["trusts"], r["blocks"]) == (
            "1789",
            "311",
            "6",
            "5",
            "23",
        )
        if r["chronos_minus_model"]:
            delta = v["Chronos", r["outcome"]] - float(r["estimate"])
            assert abs(delta - float(r["chronos_minus_model"])) < 1e-6
    for model in ["Chronos 103 x 28", "Chronos 103 x 560"]:
        assert fmt(v[model, "reduction_pct"]) + r"\%" in doc
    fig = rows(DRAFT / "figures/storage_rules_data.csv")
    for r in fig:
        for key, metric in [("reduction_all_pct", "reduction"), ("higher_peak_all_pct", "worse")]:
            assert abs(float(r[key]) - float(ordered[r["rule"]][metric])) < 1e-6
    print(f"Verified {len(summary)} matched summary rows and {len(fig)} storage rules")


if __name__ == "__main__":
    run()
