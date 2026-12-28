"""Generate the review workbook from aggregate tables only. Requires openpyxl."""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from temporal_audit import TASKS, read

OUT = Path(__file__).parent / "review_rerun"
NAMES = dict(
    zip(
        TASKS,
        [
            "SENSE",
            "Portugal",
            "Redset, 30 min",
            "ENTSO-E, 15 min",
            "Solar, 15 min",
            "Solar, 1 h",
            "Redset, 15 min",
            "Redset, 1 h",
        ],
        strict=True,
    )
)
NAMES["nhs_acute"] = "Acute hospitals"
METHODS = dict(
    history="Historical forecast",
    fixed="Best fixed schedule",
    morning="08:00 to noon",
    direct="Direct prediction",
    nested="Nested spans",
    separate="Separate spans",
    rank_choice="Selected rank mixture",
    alternative="Historical mixture",
    other="Other history",
    hindsight="Best of two durations",
    any_uniform="Any uniform block",
    threshold="Flexible dispatch",
    pathfm="PathFM",
    pathfm_mix="PathFM with history",
    pathfm_ranks_mix="PathFM ranks with history",
    transfer="SENSE model",
    length="Duration model",
    survival="Gap model",
    timing="Peak timing",
    timing_value_ties="Timing with value for ties",
)
MAIN = (*TASKS[:1], "nhs_acute", *TASKS[1:])


def values(tables, task, metric, ref="history"):
    d = tables[task]
    return d[d.metric.eq(metric) & d.ref.eq(ref)].set_index("method")


def sheet(book, title, heading, guide, headers, widths, rows, digits=3, integers=()):
    ws = book.create_sheet(title)
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:4"
    ws.freeze_panes = "B5"
    ws.sheet_properties.tabColor = "146F70"
    assert len(headers) == len(widths)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for i, (v, c, b, size) in enumerate(
        [(heading, "FFFFFF", "17334B", 15), (guide, "17334B", "E6F2F1", 11)], 1
    ):
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(headers))
        cell = ws.cell(i, 1, v)
        cell.font = Font(name="Calibri", size=size, color=c, bold=i == 1)
        cell.fill = PatternFill("solid", fgColor=b)
        cell.alignment = Alignment(wrap_text=True, vertical="center", indent=1)
        ws.row_dimensions[i].height = 34 if i == 1 else 52
    ws.row_dimensions[3].height = 6
    for i, row in enumerate([headers, *rows], 4):
        assert len(row) == len(headers)
        ws.row_dimensions[i].height = 37 if i == 4 else 23
        for j, v in enumerate(row, 1):
            t = ws.cell(i, j, None if pd.isna(v) else v)
            t.font = Font(
                name="Calibri",
                size=11,
                color="FFFFFF" if i == 4 else "19364D",
                bold=(i == 4 or j == 1),
            )
            t.fill = PatternFill(
                "solid", fgColor="136865" if i == 4 else ("F1F6F9" if i % 2 else "FFFFFF")
            )
            t.alignment = Alignment(
                vertical="center",
                horizontal="left" if isinstance(v, str) else "right",
                wrap_text=i == 4,
                indent=1,
            )
            if i != 4 and not isinstance(v, str):
                t.number_format = "#,##0" if j in integers else "0." + "0" * digits
    ws.auto_filter.ref = f"A4:{get_column_letter(len(headers))}{4 + len(rows)}"
    ws.print_area = f"A1:{get_column_letter(len(headers))}{4 + len(rows)}"


def main():
    OUT.mkdir(exist_ok=True)
    book = Workbook()
    del book[book.sheetnames[0]]
    tbl = {t: read("selected_" + t).query("block_days==14") for t in MAIN}
    rows = []
    for t in MAIN:
        m = values(tbl, t, "nine")
        r = values(tbl, t, "nine", "direct").loc["nested"]
        rows.append(
            [
                NAMES[t],
                int(r.N),
                int(r.series),
                *[
                    m.loc[k, "mean"]
                    for k in ("history", "alternative", "direct", "separate", "nested")
                ],
                r["diff"],
                r.low,
                r.high,
            ]
        )
    sheet(
        book,
        "Capacity",
        "Capacity used across nine schedules",
        "Higher values indicate greater simulated peak reduction. The last three columns compare nested spans with direct prediction in percentage points. The acute group is part of SENSE. Several tasks share series. Do not pool the rows.",
        [
            "Panel",
            "Cases",
            "Series",
            "History (%)",
            "Historical mixture (%)",
            "Direct (%)",
            "Separate spans (%)",
            "Nested spans (%)",
            "Difference",
            "Lower 95%",
            "Upper 95%",
        ],
        [24, 12, 10, 14, 18, 14, 16, 16, 15, 14, 14],
        rows,
        integers=(2, 3),
    )
    rows = []
    for t in ("nhs", "nhs_acute"):
        for k in (
            "morning",
            "fixed",
            "timing",
            "timing_value_ties",
            "history",
            "rank_choice",
            "direct",
            "separate",
            "nested",
        ):
            z = values(tbl, t, "four", "fixed").loc[k]
            vals = [
                values(tbl, t, m)["mean"].get(k)
                for m in ("full", "nine", "joint_0", "joint_5", "joint")
            ]
            rows.append([NAMES[t], METHODS[k], z["mean"], z["diff"], z.low, z.high, *vals])
    sheet(
        book,
        "Hospitals",
        "Day-ahead schedules at SENSE sites",
        "Four hours at 10% of historical mean demand. The difference and paired interval compare capacity use with the best fixed four-hour start learnt at each site. Joint decisions allow two durations or no action. Units for the final three columns are points of historical mean demand.",
        [
            "Sample",
            "Forecast or rule",
            "Four hours (%)",
            "Difference",
            "Lower 95%",
            "Upper 95%",
            "Full amount (% days)",
            "Nine settings (%)",
            "Joint, cost 0",
            "Joint, cost 5",
            "Joint, averaged over costs",
        ],
        [22, 30, 15, 15, 14, 14, 17, 17, 14, 14, 17],
        rows,
    )
    rows = []
    for t in MAIN:
        for ref in ("history", "alternative", "rank_choice", "direct", "separate"):
            if ref not in tbl[t].method.unique():
                continue
            r = values(tbl, t, "joint", ref).loc["nested"]
            rows.append(
                [
                    NAMES[t],
                    METHODS[ref],
                    r.ref_mean,
                    r["mean"],
                    r["diff"],
                    r.low,
                    r.high,
                    int(r.blocks),
                    int(r.clusters),
                ]
            )
    sheet(
        book,
        "Joint decision",
        "Net peak reduction when the operator chooses duration, start and whether to act",
        "The same forecast supports two hours at 20% or four hours at 10%. Net reduction is averaged over a uniform cost from 0 to 20 points of historical mean demand. Positive differences favour nested spans. Intervals use 14-day blocks and independent trust or series weights.",
        [
            "Panel",
            "Reference",
            "Reference mean",
            "Nested spans",
            "Difference",
            "Lower 95%",
            "Upper 95%",
            "Time blocks",
            "Clusters",
        ],
        [24, 29, 18, 17, 17, 15, 15, 14, 13],
        rows,
        4,
        (8, 9),
    )
    rows = []
    for t in TASKS[:3]:
        sp = read("temporal_specialists_test_" + t)
        for k in (
            "history",
            "alternative",
            "rank_choice",
            "separate",
            "nested",
            "length",
            "survival",
        ):
            if k not in tbl[t].method.unique() and k not in ("length", "survival"):
                continue
            vals = []
            for metric in ("duration", "gap"):
                z = values(tbl, t, metric)
                if k in ("length", "survival"):
                    z = sp[sp.metric.eq(metric)].set_index("method")
                vals.extend(
                    z.loc[k, ["mean", "diff", "low", "high"]].tolist()
                    if k in z.index
                    else [None] * 4
                )
            rows.append([NAMES[t], METHODS[k], *vals])
    sheet(
        book,
        "CRPS",
        "Forecasts of the duration and gap",
        "Lower CRPS is better. Each difference subtracts the historical forecast. Duration is measured in hours. The gap is measured in points of historical mean demand on the common grid. Empty cells indicate that a model does not supply the required distribution.",
        [
            "Panel",
            "Forecast",
            "Duration",
            "Difference",
            "Lower 95%",
            "Upper 95%",
            "Gap",
            "Difference",
            "Lower 95%",
            "Upper 95%",
        ],
        [24, 28, 15, 15, 15, 15, 15, 15, 15, 15],
        rows,
        4,
    )
    rows = []
    d = read("selected_dependence").query('metric=="nine" and method=="independent"').iloc[0]
    rows.append(
        [
            "SENSE",
            int(d.N),
            int(d.days),
            int(d.blocks),
            d["mean"] - d["diff"],
            d["mean"],
            -d["diff"],
            -d.high,
            -d.low,
            None,
        ]
    )
    for r in (
        read("fev_intervals")
        .query('method=="history" and ref=="shuffled" and block_days==14')
        .itertuples()
    ):
        base = read(r.domain + "_marginals")
        rows.append(
            [
                NAMES[r.domain],
                r.N,
                r.days,
                r.blocks,
                r.mean,
                r.ref_mean,
                r.diff,
                r.low,
                r.high,
                base.loc[base.method.eq("history"), "sql"].item(),
            ]
        )
    sheet(
        book,
        "Dependence",
        "Shuffling preserves the marginal forecasts",
        "Each comparison holds the values at each time fixed. The difference is intact minus shuffled capacity use in percentage points. The public benchmark score is the same under both arrangements. SENSE uses a separate independent permutation experiment.",
        [
            "Panel",
            "Cases",
            "Dates",
            "Blocks",
            "Intact (%)",
            "Shuffled (%)",
            "Difference",
            "Lower 95%",
            "Upper 95%",
            "Scaled quantile loss",
        ],
        [24, 14, 12, 12, 15, 16, 15, 14, 14, 21],
        rows,
        4,
        (2, 3, 4),
    )
    rows = []
    for t in TASKS[:3]:
        d = read("selected_paths_" + t)
        for k in ("pathfm", "pathfm_mix", "pathfm_ranks_mix"):
            for m, name in (
                ("nine", "Capacity (%)"),
                ("duration", "Duration CRPS"),
                ("gap", "Gap CRPS"),
                ("joint", "Net benefit"),
            ):
                r = d[d.ref.eq(k) & d.metric.eq(m) & d.method.eq("nested")].iloc[0]
                rows.append(
                    [
                        NAMES[t],
                        int(r.N),
                        METHODS[k],
                        name,
                        r.ref_mean,
                        r["mean"],
                        r["diff"],
                        r.low,
                        r.high,
                    ]
                )
    sheet(
        book,
        "PathFM",
        "Matched observations with PathFM forecasts",
        "The difference subtracts the PathFM reference from nested spans on identical dates. Negative values favour nested spans for CRPS. Positive values favour nested spans for capacity and net benefit. Each series has equal weight.",
        [
            "Panel",
            "Cases",
            "Reference",
            "Metric",
            "Reference mean",
            "Nested spans",
            "Difference",
            "Lower 95%",
            "Upper 95%",
        ],
        [22, 12, 29, 20, 16, 16, 15, 15, 15],
        rows,
        4,
        (2,),
    )
    rows = []
    for t in TASKS[:3]:
        d = read("sample_efficiency_" + t).query(
            'method=="nested_mix" and metric=="nine" and statistic=="level"'
        )
        for f, g in d.groupby("fraction"):
            for k, label in (
                ("value_mix", "Direct prediction"),
                ("separate_mix", "Separate spans"),
            ):
                r = g[g.ref.eq(k)].iloc[0]
                rows.append(
                    [
                        NAMES[t],
                        f,
                        int(r.profiles),
                        label,
                        r["mean"] - r["diff"],
                        r["mean"],
                        r["diff"],
                        r.low,
                        r.high,
                    ]
                )
    sheet(
        book,
        "Training size",
        "Training sample size and simulated capacity use",
        "This sensitivity uses the same fixed design across label budgets. Every model uses the same subset of labels and an equal mixture with history. The last columns compare nested spans with each reference in percentage points of capacity.",
        [
            "Panel",
            "Labels (%)",
            "Profiles",
            "Reference",
            "Reference (%)",
            "Nested spans (%)",
            "Difference",
            "Lower 95%",
            "Upper 95%",
        ],
        [23, 15, 14, 24, 17, 18, 16, 15, 15],
        rows,
        3,
        (2, 3),
    )
    rows = []
    for t in TASKS:
        for r in read("validation_choice_" + t).itertuples():
            rows.append(
                [
                    NAMES[t],
                    METHODS[r.method],
                    r.training,
                    r.validation,
                    r.refit,
                    r.dates,
                    {
                        "nested": "Nested likelihood",
                        "separate": "Separate likelihood",
                        "squared": "Squared error",
                        "value": "Cross entropy",
                        "alternative": "Historical",
                    }[r.loss],
                    r.width or None,
                    r.floor or None,
                    r.epoch or None,
                    r.weight,
                ]
            )
    sheet(
        book,
        "Selection",
        "Model choice on training dates",
        "The initial fit ends before the validation period. The final fit uses all eligible labels. Weight is the share assigned to the fitted model or alternative history. The broader comparison of clinical import ranks is separate. Test scores played no role in the selection script.",
        [
            "Panel",
            "Forecast",
            "Initial fit",
            "Validation",
            "Refit",
            "Validation dates",
            "Objective",
            "Width",
            "SD floor",
            "Epochs",
            "Weight",
        ],
        [24, 24, 13, 14, 13, 15, 23, 11, 12, 11, 12],
        rows,
        2,
        (3, 4, 5, 6, 8, 10),
    )
    file = OUT / "results.xlsx"
    book.save(file)
    restored = load_workbook(file, read_only=True)
    for a, b in zip(book, restored, strict=True):
        assert a.title == b.title and a.max_row == b.max_row and a.max_column == b.max_column
        assert all(cell.data_type != "f" for row in b for cell in row)
    print("Workbook checked", file, len(restored.sheetnames), "sheets")


if __name__ == "__main__":
    main()
