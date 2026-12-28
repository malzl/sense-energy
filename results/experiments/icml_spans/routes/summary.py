"""Combine the aggregate tables and check the contrasts before export."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).parent
T = HERE / "evaluation/tables"
labels = {
    "nhs": "SENSE",
    "electricity": "Portugal",
    "redset": "Redset 30 min",
    "fev_entsoe_15T": "ENTSO-E 15 min",
    "fev_solar_with_weather_1H": "Solar hourly",
    "fev_solar_with_weather_15T": "Solar 15 min",
    "fev_redset_1H": "Redset hourly",
    "fev_redset_15T": "Redset 15 min",
    "fev_redset_5T": "Redset 5 min",
    "fev_bizitobs_l2c_1H": "BizitObs hourly",
    "fev_bizitobs_l2c_5T": "BizitObs 5 min",
    "fev_epf_np": "Nordic prices",
    "fev_LOOP_SEATTLE_5T": "Seattle 5 min",
}
for p in ("nhs", "redset", "electricity"):
    labels[p + "_matched"] = labels[p] + " paired"
methods = {
    "history": "Reference trajectories",
    "shuffled": "Shuffled",
    "sorted": "Comonotone",
    "levels": "Past level ranks",
    "weekday": "Day type ranks",
    "independent": "Independent ranks",
    "gaussian": "Gaussian ranks",
    "pathfm": "PathFM",
    "pathfm_ranks": "PathFM ranks",
    "below": "Below peak band",
    "near": "Near peak",
}
metrics = {
    "energy": "Energy",
    "variogram": "Variogram",
    "span_brier": "Span Brier",
    "gap_all": "Gap CRPS, all",
    "gap_four": "Gap CRPS, 4 h",
    "value_mse": "Value MSE",
    "nine": "Capacity use",
    "joint": "Net benefit",
    "log_01": "Log, 1% mix",
    "zero_support": "Zero support",
    "uncovered_mass": "Uncovered mass",
    "log_001": "Log, 0.1% mix",
    "log_05": "Log, 5% mix",
    "changed": "% altered",
    "absolute_change": "Absolute change",
}


def combine(folder, pattern):
    return pd.concat([pd.read_csv(x) for x in sorted(folder.glob(pattern))], ignore_index=True)


pairs = combine(T, "pairs_*.csv")
low = combine(T, "perturb_*.csv")
matched = combine(T, "matched_swap_*.csv")
assert [x.task.nunique() for x in (pairs, low, matched)] == [16, 13, 8]
for data in [pairs, low, matched]:
    assert not data.duplicated(["task", "metric", "method", "ref", "block_days"]).any()
    assert (data.low <= data.high).all()
    np.testing.assert_allclose(data["mean"] - data.ref_mean, data["diff"], atol=1e-12)
    assert data.task.isin(labels).all() and data.method.isin(methods).all()
    assert data.metric.isin(metrics).all()
for df in [low, matched]:
    same = df.query(
        "method=='below' and metric not in ['energy','variogram','changed','absolute_change']"
    )
    assert same["diff"].abs().max() < 1e-9


def wide(z):
    return z.pivot(index="task", columns="metric", values="diff")


def contrast(z):
    t = z[z.block_days == 14]
    y = t.query("metric=='nine'").set_index("task")[
        ["N", "series", "blocks", "ref_mean", "mean", "diff", "low", "high"]
    ]
    m = wide(t)
    g = t.query("metric=='joint'").set_index("task")[["diff", "low", "high"]]
    y.columns = [
        "Cases",
        "Series",
        "Time blocks",
        "Ref. use %",
        "Other use %",
        "Δ use (pp)",
        "Low use",
        "High use",
    ]
    g.columns = ["Δ net benefit", "Low benefit", "High benefit"]
    parts = [
        y,
        g,
        m[["energy", "variogram", "gap_all", "span_brier", "value_mse"]].rename(
            columns=lambda c: "Δ " + metrics[c]
        ),
    ]
    if "changed" in m:
        u = t.query("metric=='changed'").set_index("task")[["ref_mean", "mean"]]
        u.columns = ["Ref. altered %", "Other altered %"]
        parts.append(u)
    out = pd.concat(parts, axis=1).reindex([k for k in labels if k in y.index])
    out.index = out.index.map(labels)
    return out.rename_axis("Panel").reset_index()


a = pairs.query("method=='shuffled' and ref=='history' and not task.str.endswith('matched')")
b = low.query("ref=='below' and method=='near'")
c = matched.query("ref=='below' and method=='near'")
assert contrast(a)["Cases"].sum() == 49138 + 4710
rank = []
for panel, x in [("Column shuffle", a), ("Near vs below", b), ("Equal counts", c)]:
    w = wide(x[x.block_days == 14])
    for benefit in ["nine", "joint"]:
        out = dict(Experiment=panel, Outcome=metrics[benefit], Panels=len(w))
        for metric in [
            "energy",
            "variogram",
            "gap_all",
            "gap_four",
            "span_brier",
            "log_01",
            "value_mse",
        ]:
            out[metrics[metric]] = int((w[benefit] * w[metric] < 0).sum())
        rank.append(out)
pd.DataFrame(rank).to_csv(T / "agreement.csv", index=False)
storage = pd.read_csv(HERE / "coverage/records.csv")
ref = pd.concat(
    [
        pd.read_csv(HERE / "coverage/compression_forecasts.csv"),
        pd.read_csv(HERE / "coverage/compression.csv").assign(
            panel="fev_redset_5T", method="history"
        ),
    ]
).query("not deduplicate")
s = storage.merge(
    ref[
        [
            "panel",
            "method",
            "levels_evaluated",
            "max_value_error",
            "mean_triples_per_path",
            "triple_bytes",
            "dense_value_bytes",
        ]
    ],
    on=["panel", "method"],
    validate="one_to_one",
)
assert s.levels_evaluated.sum() == 693493200 and s.max_value_error.max() < 1e-14
assert (s.span_bytes == s.triple_bytes).all()
s["Ratio, spans"] = s.original_bytes / s.span_bytes
s["Ratio, records"] = s.original_bytes / s.capped_records_bytes
s.panel = s.panel.map(labels)
s.method = s.method.replace(
    {"chronos3_error_ranks": "Chronos 3 ranks", "pathfm": "PathFM", "history": "History"}
)
s = s.drop(columns=["triple_bytes"]).rename(
    columns={
        "panel": "Panel",
        "method": "Forecast",
        "origins": "Cases",
        "paths": "Paths",
        "T": "Readings",
        "H": "Max. length",
        "levels_evaluated": "Queries checked",
        "max_value_error": "Max. error",
        "mean_triples_per_path": "Triples per path",
        "original_bytes": "Original bytes",
        "span_bytes": "Span bytes",
        "span_small_endpoints": "Short endpoints",
        "near_peak_bytes": "Near peak bytes",
        "records_bytes": "Record bytes",
        "capped_records_bytes": "Capped records",
        "dense_value_bytes": "Dense bytes",
    }
)


def details(z):
    cols = [
        "task",
        "method",
        "ref",
        "metric",
        "ref_mean",
        "mean",
        "diff",
        "low",
        "high",
        "N",
        "series",
        "clusters",
        "block_days",
        "blocks",
    ]
    z = z[cols].copy()
    z.task = z.task.map(labels)
    z.method = z.method.map(methods)
    z.ref = z.ref.map(methods)
    z.metric = z.metric.map(metrics)
    z.columns = [
        "Panel",
        "Other forecast",
        "Reference",
        "Measure",
        "Reference mean",
        "Other mean",
        "Difference",
        "Lower 95%",
        "Upper 95%",
        "Cases",
        "Series",
        "Clusters",
        "Block days",
        "Time blocks",
    ]
    return z


def actions(kind):
    z = combine(HERE / "dispatch", kind + "_*.csv")
    np.testing.assert_allclose(z["mean"] - z.ref_mean, z["diff"], atol=1e-12)
    z["domain"] = z.domain.map(labels)
    z.forecast = z.forecast.replace({"t2": "History to t−2", "archive": "Chronos 3 ranks"})
    z["sample"] = z["sample"].replace({"full": "All", "acute": "Acute"})
    keys = [
        "domain",
        "sample",
        "forecast",
        "method",
        "ref",
        "ref_mean",
        "mean",
        "diff",
        "low",
        "high",
        "N",
        "series",
    ]
    if kind == "two_windows":
        keys.insert(3, "scenario")
        keys += ["actions", "ref_actions", "pct_split"]
    z = z[keys].copy()
    names = {
        "all_blocks": "All single blocks",
        "short_menu": "2 h or 4 h",
        "instant": "Current interval",
        "one_slot_delay": "Previous interval",
        "best_block_oracle": "Best block in hindsight",
        "dispatch_oracle": "Perfect foresight",
        "all_split": "All blocks and splits",
        "all_single": "All single blocks",
        "short_single": "2 h or 4 h",
        "short_split": "2 h or 4 h with splits",
        "two_single": "2 h",
        "four_single": "4 h",
        "two_split": "2 h with split",
        "four_split": "4 h with split",
        "even_split": "Even lengths and splits",
        "even_single": "Even lengths",
    }
    for k in ["method", "ref"]:
        z[k] = z[k].replace(names)
    return z.rename(
        columns={
            "domain": "Panel",
            "sample": "Sample",
            "forecast": "Forecast",
            "method": "Other action",
            "ref": "Reference",
            "ref_mean": "Ref. mean",
            "mean": "Other mean",
            "diff": "Difference",
            "low": "Lower 95%",
            "high": "Upper 95%",
            "N": "Cases",
            "series": "Series",
            "scenario": "Information",
            "actions": "Options",
            "ref_actions": "Ref. options",
            "pct_split": "% split",
        }
    )


notes = [
    ("Scope", "Exploratory analysis of existing forecasts. The manuscript is unchanged."),
    ("Differences", "Other minus reference. Lower scores and higher benefits are preferred."),
    (
        "Capacity use",
        "Percentage of nominal power that lowers the daily peak, averaged over nine settings.",
    ),
    (
        "Net benefit",
        "Expected benefit with a uniform fee. Units are points of the historical mean.",
    ),
    (
        "Uncertainty",
        "Paired intervals for differences, conditional on the forecasts. Time blocks span 14 days unless specified.",
    ),
    (
        "Dependence",
        "Panels share observations. Some have only 1–2 blocks. See the accompanying notes before interpreting intervals.",
    ),
    ("Column shuffle", "Reference trajectories versus a separate permutation of each time column."),
    (
        "Near vs below",
        "Reference changes low readings only. The alternative changes readings near each member peak.",
    ),
    (
        "Equal counts",
        "The same number of entries change at every time. The size of each change can differ.",
    ),
    (
        "Agreement",
        "Number of panels where the lower score and higher benefit favour the same forecast. Descriptive only.",
    ),
    (
        "Storage",
        "Uncompressed bytes, with original precision. The last columns divide original payload by each compact payload.",
    ),
    (
        "Thresholds and splits",
        "Simulated fall in daily peak, in points of historical mean demand. Current-interval response is idealised.",
    ),
    (
        "Paired samples",
        "The three PathFM subsets overlap the full panels. Only raw PathFM uses different marginal distributions.",
    ),
    (
        "Log loss",
        "Zero support is a proportion. Span log losses use uniform smoothing at the stated percentage.",
    ),
    (
        "Reproduction",
        "See the linked research notes and scripts in the same folder. No individual forecasts or site records appear here.",
    ),
]
sheets = {
    "Read me": pd.DataFrame(notes, columns=["Topic", "Interpretation"]),
    "Storage": s,
    "Column shuffle": contrast(a),
    "Near vs below": contrast(b),
    "Equal counts": contrast(c),
    "Agreement": pd.DataFrame(rank),
    "Thresholds": actions("blocks"),
    "Splits": actions("two_windows"),
    "Forecast pairs": details(pairs),
    "Peak changes": details(low),
    "Paired changes": details(matched),
    "Known laws": pd.read_csv(T / "counterexamples.csv"),
}
file = HERE / "results.xlsx"
with pd.ExcelWriter(file, engine="openpyxl") as writer:
    for label, frame in sheets.items():
        frame.to_excel(writer, sheet_name=label, index=False)
        sheet = writer.sheets[label]
        sheet.freeze_panes = "B2" if label != "Forecast pairs" else "E2"
        sheet.sheet_view.showGridLines = False
        sheet.auto_filter.ref = sheet.dimensions
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.sheet_properties.tabColor = (
            "175862"
            if label not in ("Forecast pairs", "Peak changes", "Paired changes")
            else "618491"
        )
        for i, col in enumerate(frame.columns, 1):
            width = max(len(str(col)) + 5, 15)
            if frame[col].dtype == object:
                width = max(width, min(35, frame[col].astype(str).str.len().max() + 3))
            if label == "Read me" and i == 2:
                width = 112
            sheet.column_dimensions[get_column_letter(i)].width = float(width)
        for i, row in enumerate(sheet.iter_rows(), 1):
            if i == 1 or label == "Read me":
                sheet.row_dimensions[i].height = 29
            for cell in row:
                if i == 1:
                    cell.fill = PatternFill("solid", fgColor="103F4B")
                    cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
                    cell.alignment = Alignment(vertical="center")
                else:
                    if i % 2 == 0:
                        cell.fill = PatternFill("solid", fgColor="EAF4F3")
                    if label == "Read me":
                        cell.alignment = Alignment(wrap_text=True, vertical="center")
                    if isinstance(cell.value, float):
                        cell.number_format = (
                            "0.00E+00"
                            if abs(cell.value) < 1e-6 and abs(cell.value) > 0
                            else "#,##0.000000"
                        )
                    if isinstance(cell.value, int):
                        cell.number_format = "#,##0"
book = load_workbook(file, read_only=True)
for label, frame in sheets.items():
    assert book[label].max_row == len(frame) + 1
book.close()
if (HERE / "findings.md").exists():
    with ZipFile(HERE / "analysis.zip", "w", compression=ZIP_DEFLATED) as z:
        for f in sorted(HERE.rglob("*")):
            if (
                f.suffix in {".py", ".cpp", ".csv", ".xlsx", ".md"}
                and f.is_file()
                and not f.name.startswith("~")
            ):
                z.write(f, f.relative_to(HERE.parent))
    with ZipFile(HERE / "analysis.zip") as z:
        assert z.testzip() is None
        print(len(z.namelist()), "files")
print("Workbook checked")
