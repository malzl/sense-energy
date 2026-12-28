"""Build the aggregate tables and a separate, local-only workbook of paired site scores."""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HOME = Path(__file__).resolve().parents[3] / "results/experiments/clinical_review/profiles"
OUT = HOME / "visitation"
PRIVATE = HOME / "rolling/private/visit_score_audit"
FOCUS = ["all", "acute", "other_inpatient", "other_clinical", "mental_health"]
GREEN = "066A64"
NAVY = "17354D"


def read(name, root=OUT):
    return pd.read_csv(root / (name + ".csv")).drop(columns="attribution", errors="ignore")


def put(ws, row, col, value, fill=None, bold=False, size=10, white=False):
    cell = ws.cell(row, col, value)
    cell.font = Font(name="Calibri", size=size, color="FFFFFF" if white else NAVY, bold=bold)
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)
    cell.alignment = Alignment(vertical="center", wrap_text=row <= 4)
    if isinstance(value, float):
        cell.number_format = "#,##0.000;-#,##0.000;0.000"
    if isinstance(value, int):
        cell.number_format = "#,##0"
    return cell


def start(title, notes):
    book = Workbook()
    w = book.active
    w.title = "Guide"
    w.sheet_view.showGridLines = False
    w.column_dimensions["A"].width = 25
    w.column_dimensions["B"].width = 115
    w.merge_cells("A1:B1")
    put(w, 1, 1, title, NAVY, True, 16, True)
    w.row_dimensions[1].height = 36
    credit = pd.read_csv(OUT / "forecast_comparisons.csv", nrows=1).loc[0, "attribution"]
    notes = notes + [
        (
            "Interpretation",
            "Negative changes favour adding visits or weather. CRPS and MAE are percentages of each site’s estimation mean. Changes are percentage points unless labelled relative. A site counts as improved for any decrease before rounding.",
        ),
        (
            "Forecast design",
            "Daily 16:30 issues. The visit test includes 582,157 scored half-hours across 61 issues in November and December 2024. The baselines already use meter history, the calendar and the local temperature forecast. Only earlier visit counts enter the models.",
        ),
        (
            "Sample size",
            "Weekly estimates weight sites equally. A single target may occur at several leads. Five issue blocks are too few for reliable confidence limits in the visit test. A range from dropping blocks is a sensitivity check. Blank cells mark missing or unsupported results.",
        ),
        (
            "Clinical groups",
            "Mental health is a subset of other inpatient sites. The visit forecasts cover six mental health sites in three trusts. The linked descriptive sample covers four in two trusts.",
        ),
        (
            "Weather",
            "Issued groups use the 00 UTC ECMWF forecast for the six complete calendar days after issue. Freezing means any of four six-hourly temperatures below zero. Precipitation uses the sum of four six-hour totals. Realised weather only defines retrospective groups.",
        ),
        ("Data credits", credit),
        (
            "Weather credits",
            "Contains ECMWF open data (CC BY 4.0), modified Copernicus Climate Change Service information (ERA5) and Copernicus Atmosphere Monitoring Service information. Neither the European Commission nor ECMWF is responsible for use of this information.",
        ),
    ]
    for j, (k, v) in enumerate(notes, 2):
        put(w, j, 1, k, "E2F0EF", True)
        c = put(w, j, 2, v, "F4F8FA" if j % 2 == 0 else "FFFFFF")
        c.alignment = Alignment(wrap_text=True, vertical="center")
        w.row_dimensions[j].height = max(43, 18 * ((len(v) // 95) + 1))
    return book


def sheet(book, title, desc, d, freeze=2, sign=()):
    assert len(d) and not d.columns.duplicated().any()
    w = book.create_sheet(title)
    w.sheet_view.showGridLines = False
    w.sheet_view.zoomScale = 85
    for j, (v, color) in enumerate([(title, NAVY), (desc, GREEN)], 1):
        w.merge_cells(start_row=j, start_column=1, end_row=j, end_column=max(6, min(9, d.shape[1])))
        put(w, j, 1, v, color, True, 14 if j == 1 else 10, True)
        w.row_dimensions[j].height = 28 if j == 1 else 36
    for k, key in enumerate(d.columns, 1):
        val = (
            key.replace("_", " ")
            .replace("crps", "CRPS")
            .replace("mae", "MAE")
            .replace("pct", "%")
            .replace("hi95", "upper 95%")
            .replace("lo95", "lower 95%")
        )
        put(w, 4, k, val[0].upper() + val[1:], "DAE9F0", True)
        w.column_dimensions[get_column_letter(k)].width = min(
            35,
            max(
                14,
                min(len(val) + 4, 22),
                d[key].astype(str).str.len().max() + 3 if d[key].dtype == "object" else 14,
            ),
        )
    w.row_dimensions[4].height = 41
    for j, values in enumerate(d.itertuples(index=False, name=None), 5):
        for k, value in enumerate(values, 1):
            put(w, j, k, None if pd.isna(value) else value, "F0F6F8" if j % 2 else None)
        w.row_dimensions[j].height = 17
    w.freeze_panes = get_column_letter(freeze + 1) + "5"
    w.auto_filter.ref = f"A4:{get_column_letter(d.shape[1])}{len(d) + 4}"
    for name in sign:
        k = get_column_letter(d.columns.get_loc(name) + 1)
        w.conditional_formatting.add(
            f"{k}5:{k}{len(d) + 4}",
            CellIsRule(operator="lessThan", formula=["0"], font=Font(color=GREEN, bold=True)),
        )
    w.print_title_rows = "1:4"


def finish(book, path):
    book.save(path)
    review = load_workbook(path, read_only=True)
    for s, src in zip(review, book, strict=True):
        assert s.max_row == src.max_row and s.title == src.title
    review.close()
    print(path.name, len(book.sheetnames), "sheets")


def verify_rows():
    """Compare every signed change, denominator and count in Tables 15–16 to the audit."""
    doc = (HOME / "revision/supplements.tex").read_text()
    m = read("repeatability").set_index(["model", "service"])
    c = read("condition_contrasts").set_index(["model", "service", "condition"])
    labels = {
        "all": "All sites",
        "acute": "Acute hospitals",
        "other_inpatient": "Other inpatient sites",
        "other_clinical": "Other clinical sites",
        "mental_health": "Mental health sites",
    }
    for marker in ["Visits", "Weather"]:
        body = doc.split("% " + marker + " table start\n", 1)[1].split(
            "% " + marker + " table end", 1
        )[0]
        expected = []
        for model in ["LightGBM", "Chronos-3 Large"]:
            expected.append(model)
            for service, label in labels.items():
                a = m.loc[model, service]
                if marker == "Visits":
                    row = [f"{a.change:+.3f}", f"{a.improved:.0f} of {a.sites:.0f}"]
                    row.extend(
                        f"{a[k]:.0f} of {a.paired_sites:.0f}"
                        for k in ["better_nov", "better_dec", "both_months"]
                    )
                else:
                    x = c.loc[model, service, "issued_freeze"]
                    y = c.loc[model, service, "issued_precip10"]
                    assert x.sites == y.sites == a.sites
                    row = [f"{v:+.3f}" for v in [x.on, x.stale, x.off, y.on, y.off]]
                expected.append(" & ".join([label, *row]))
        got = []
        for line in body.splitlines():
            if line.startswith(r"\addlinespace"):
                continue
            if line.startswith(r"\multicolumn"):
                got.append(line.split(r"\emph{")[1].split("}")[0])
            else:
                got.append(line.rstrip("\\").replace("$", ""))
        assert expected == got, marker
    print("Verified 20 rows in Supplementary Tables 15 and 16.")


def tables():
    verify_rows()
    book = start(
        "Hospital electricity demand   /   Temperature and visits",
        [
            (
                "Temperature",
                "The 77-site test runs from April 2025 to May 2026. All 220 comparisons cover five models, four groups and 11 lead windows. Confidence limits use 3,999 paired draws with common weights on 14-day blocks of issue dates. Chronos-2 provides 21 quantiles. The other models use 103.",
            ),
            (
                "Earlier visits",
                "November and December columns use the 30 sites with targets in both months. Both months means a lower CRPS in each. Stale means the counts were delayed by another week. See Supplementary Tables 14–16.",
            ),
            (
                "Descriptive analysis",
                "The 2024 linked sample includes 23 sites with complete matched days, all in the separate 31-site test. Visits are mobile phone estimates. They do not measure simultaneous occupancy, emergency admissions or type of activity.",
            ),
            (
                "Using the tables",
                "The 1% criterion is descriptive. Weather and service comparisons are exploratory. Use the filters in row 4. See README.md beside this workbook for thresholds, lags, support and limitations.",
            ),
        ],
    )
    base = read("supplementary_data_3", HOME / "revision")
    temp = base.query("change=='Temperature'").copy()
    assert len(temp) == 220 and temp.groupby(["model", "service"]).size().eq(11).all()
    cols = [
        "model",
        "service",
        "lead_window",
        "sites",
        "reference_crps_pct",
        "crps_pct",
        "difference_pp",
        "difference_lo95",
        "difference_hi95",
        "sites_improved",
        "forecasts",
        "levels",
        "reference_crps_lo95",
        "reference_crps_hi95",
        "crps_lo95",
        "crps_hi95",
        "reference_mae_pct",
        "mae_pct",
        "reference_coverage80_pct",
        "coverage80_pct",
        "reference_width80_pct",
        "width80_pct",
        "blocks",
    ]
    sheet(
        book,
        "Temperature weekly",
        "Table 3. Calendar and meter history compared with the same model plus local temperature. Negative changes indicate greater accuracy.",
        temp.query("service=='All' and lead_window=='week'")[cols],
        sign=["difference_pp"],
    )
    sheet(
        book,
        "Temperature full",
        "Weekly, lead-day and first-day calendar comparisons by service. CRPS, MAE, central 80% coverage and interval width where available.",
        temp[cols].sort_values(cols[:3]),
        sign=["difference_pp"],
    )
    visit = base.query('run in ["visits","cpu_visits"]').copy()
    assert len(visit) == 16 and visit.levels.eq(103).all()
    sheet(
        book,
        "Visit scores",
        "Both models use all 103 quantiles. Lead days are successive 24-hour windows from issue.",
        visit[[c for c in cols if "95" not in c]].sort_values(["model", "lead_window"]),
        sign=["difference_pp"],
    )
    rep = read("repeatability")
    core = rep[rep.service.isin(FOCUS)]
    sheet(
        book,
        "Repeatability",
        "Supplementary Table 15. Monthly results use common sites. The 1% counts are relative to the reference score.",
        core[
            [
                "service",
                "model",
                "sites",
                "trusts",
                "reference",
                "with_visits",
                "change",
                "improved",
                "improved_both_models",
                "paired_sites",
                "better_nov",
                "better_dec",
                "both_months",
                "nov_mean",
                "dec_mean",
                "rel_1pct",
                "rel_worse_1pct",
                "both_months_1pct",
                "stale",
                "stable_omit",
                "min_omit_trust",
                "max_omit_trust",
            ]
        ],
        sign=["change", "nov_mean", "dec_mean", "stale"],
    )
    cond = read("condition_contrasts")
    keys = [
        "service",
        "condition",
        "model",
        "sites",
        "trusts",
        "dates",
        "cases",
        "reference",
        "on",
        "off",
        "gap",
        "improved",
        "improved_off",
        "stronger_on",
        "both_models",
        "stale",
        "nov_dates",
        "dec_dates",
        "site_days",
        "december_site_days",
    ]
    for title, which, desc in [
        (
            "Issued weather",
            [
                "issued_freeze",
                "issued_precip10",
                "issued_mean_freeze",
                "issued_mean_precip10",
                "issued_cold",
                "issued_wind6",
                "issued_humid90",
                "issued_solar1",
            ],
            "Supplementary Table 16 plus sensitivity checks. On and off are CRPS changes when the condition is present and absent. Gap equals on minus off.",
        ),
        (
            "Realised weather",
            [
                "cold",
                "minimum_below_zero",
                "rain_10mm",
                "snow_1mm",
                "frost_wet",
                "frost_dry",
                "dry",
            ],
            "ERA5 on the target date. Equal weight for sites with observations in both conditions. Snow is in mm water equivalent.",
        ),
        (
            "Visit levels",
            [
                "high_visits",
                "low_visits",
                "usual_visits",
                "prior_rise",
                "prior_fall",
                "prior_above_four",
                "prior_below_four",
            ],
            "High and low use actual target-day counts only for scoring. Prior rises and falls use counts available at the time of issue.",
        ),
    ]:
        sheet(
            book,
            title,
            desc,
            cond[cond.condition.isin(which) & cond.service.isin(FOCUS)][keys],
            3,
            ["on", "off", "gap"],
        )
    sheet(
        book,
        "Dates and lead times",
        "Same sites in each pair. A period may have fewer sites with both types of weather. Days 1–6 here are calendar days.",
        read("weather_periods"),
        3,
        ["on", "off", "stale"],
    )
    sheet(
        book,
        "Site characteristics",
        "Overlapping groups. The larger and smaller area groups each have 15 sites. See README.md for pre-test descriptors.",
        rep,
        2,
        ["change", "nov_mean", "dec_mean"],
    )
    fc = read("forecast_comparisons")
    sheet(
        book,
        "Services and leads",
        "All 24-hour issue results plus 12-hour and 6-hour LightGBM checks. The stale runs delay visit inputs by another seven days.",
        fc[fc.category.isin(FOCUS + ["matched_23"])],
        3,
        ["difference_pp"],
    )
    sheet(
        book,
        "Matched days",
        "Mean of site-specific correlations with 95% intervals from 3,999 common month resamples. With snow is the full adjustment.",
        read("correlation_intervals"),
    )
    pairs = read("matched_contrasts")
    sheet(
        book,
        "Busy and quiet",
        "Largest minus smallest visit count within site, weekday and month. Mean and median differences in points of the relevant site mean.",
        pairs.query(
            'event=="busy" and metric in ["visits","imports","daytime","afternoon","night","evening"]'
        ),
    )
    sheet(
        book,
        "Half hours",
        "Busy minus quiet days. Each time is the start of a half-hour. All 48 slots have the same site denominator. Paired quartiles describe sites.",
        read("matched_profiles").query('event=="busy"'),
    )
    sheet(
        book,
        "Visit associations",
        "Mean correlation after matching the calendar. Traffic, pollutants and pollen are also adjusted for weather. Samples vary by variable.",
        read("covariate_links"),
    )
    sheet(
        book,
        "Weather lags",
        "Positive lag means days after exposure. Estimated changes in percentage points of each site mean. Sparse events have no interval.",
        read("adjusted_lags").query('outcome in ["visits","imports"]'),
        3,
    )
    sheet(
        book,
        "Weather contrasts",
        "Same weekday and month, condition present minus absent. Quartiles describe variation among sites. These values support the four-panel brief.",
        pairs.query('lag_days==0 and metric in ["visits","imports"] and event!="busy"'),
    )
    sheet(
        book,
        "Adjusted profiles",
        "Mean change per 10 points of each site’s visit mean after calendar and weather adjustment. Common month weights. See the sensitivity checks.",
        read("adjusted_periods"),
    )
    sheet(
        book,
        "Adjusted half hours",
        "Sim low and sim high are simultaneous bands within each group and sample over the full 48 half-hours.",
        read("adjusted_half_hours"),
    )
    finish(book, OUT / "temperature_and_visits.xlsx")
    book = start(
        "Private working tables   /   Visits at 31 sites",
        [
            (
                "Local use only",
                "These working tables contain pseudonymous paired site scores. Keep them on the private scoring host. The site code does not identify a trust. The two models use the same site codes.",
            ),
            (
                "Site scores",
                "Week, Nov and Dec are changes in CRPS in percentage points. Relative, Nov rel and Dec rel are relative changes in percent. December disjoint uses only forecasts issued in December. Wins counts the fortnightly issue blocks with lower CRPS.",
            ),
            (
                "Conditions",
                "On and off are the changes in CRPS within a site with and without a condition. Gap is their difference. Days counts distinct target dates. Cells based on one or two dates are particularly unstable.",
            ),
        ],
    )
    d = read("sites", PRIVATE)
    assert d.shape[0] == 62 and d.code.nunique() == 31 and d.dec.notna().sum() == 60
    assert (d.groupby("code").week.max() < 0).sum() == 8
    sheet(
        book,
        "Sites",
        "Signed changes by model and site. One acute hospital contributed November only. The last two columns show the limits after omitting one fortnight at a time.",
        d,
        3,
        ["week", "nov", "dec", "relative"],
    )
    q = read("conditions", PRIVATE).merge(
        d[["model", "code", "service"]], on=["model", "code"], validate="many_to_one"
    )
    sheet(
        book,
        "Weather and visits",
        "Filter by code or weather condition. Forecasts and realised weather are separate comparisons.",
        q[["code", "model", "service", "condition", "days", "on", "off", "gap"]].sort_values(
            ["code", "model", "condition"]
        ),
        2,
        ["on", "off", "gap"],
    )
    finish(book, PRIVATE / "site_scores.xlsx")


if __name__ == "__main__":
    tables()
