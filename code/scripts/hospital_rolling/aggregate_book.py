"""Build the filterable research plan from aggregate_plan.tables()."""

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as col

NAVY, SEA, RUST, BLUE = "17354A", "086B6A", "994529", "305888"
PALE, SKY, WHITE = "E6F3F0", "F1F6FA", "FFFFFF"
SHEETS = {
    "Matrix": (
        "Experiment matrix",
        "Each row covers three targets and every listed schedule. Filter by stage and panel first. Levels counts quantiles, 19 empirical observations or one point estimate. Work describes the source or task, not its completion.",
        "ID|Stage|Panel|Period|Window|Method|Inputs|Configuration|Levels|Refresh (h)|Windows|Targets|Work",
        [11, 10, 13, 12, 16, 36, 39, 23, 11, 16, 13, 23, 36],
        "D5",
        SEA,
    ),
    "Targets": (
        "What each output measures",
        "E is energy in kWh per half-hour, n is the window length in half-hours and m is mean half-hour energy in estimation. Multiply the scaled scores by 100. Head indices start at zero.",
        "Target|Head index|Quantity|Unit|From readings|Scale|Tail event",
        [14, 16, 36, 10, 22, 17, 18],
        "B5",
        SEA,
    ),
    "Windows": (
        "Which readings enter each forecast",
        "Local issue time in England. Indices start at zero and the stop index is excluded. Hours run from issue to window boundaries. Rows marked No extend beyond one week. Exclude windows crossing clock changes.",
        "Window|Day|Issue time|Start index|Stop index|Slots|Start (h)|End (h)|Within 168 h",
        [17, 11, 16, 16, 16, 11, 14, 14, 18],
        "D5",
        BLUE,
    ),
    "Support": (
        "Eligible windows by refresh schedule",
        "Each case is one unit, issue and window with all target readings present. Counts precede model checks. Schedules overlap. Additional meters are already included in Meters. For cumulative windows, day is duration in days.",
        "Period|Panel|Window|Refresh (h)|Day|Scheduled issues|Eligible cases",
        [15, 25, 19, 17, 12, 23, 21],
        "C5",
        BLUE,
    ),
    "By issue": (
        "Eligible windows by local issue time",
        "Time eligible counts issues surviving the date and clock checks. Units counts distinct series with at least one usable case. Eligible cases also require sufficient history and complete outcomes.",
        "Period|Panel|Window|Day|Issue time|Issues|Time eligible|Units|Eligible cases",
        [13, 23, 17, 10, 15, 12, 17, 12, 18],
        "C5",
        BLUE,
    ),
}


def write(ws, row, start, end, value, bg=WHITE, ink=NAVY, size=11, bold=False, align="left"):
    if end > start:
        ws.merge_cells(start_row=row, start_column=start, end_row=row, end_column=end)
    c = ws.cell(row, start, value)
    c.fill = PatternFill("solid", fgColor=bg)
    c.font = Font(name="Calibri", size=size, color=ink, bold=bold)
    c.alignment = Alignment(
        horizontal=align, vertical="center", wrap_text=True, indent=int(align != "center")
    )
    if isinstance(value, int):
        c.number_format = "#,##0"
    return c


def setup(ws, widths, title, note, hue):
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.tabColor = hue
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[col(i)].width = w
    write(ws, 1, 1, len(widths), title, NAVY, WHITE, 17, True)
    write(ws, 2, 1, len(widths), note, SKY, NAVY)
    ws.row_dimensions[1].height = 37
    ws.row_dimensions[2].height = 40
    ws.row_dimensions[3].height = 7


def overview(ws, frames):
    stages = frames["Matrix"].stage.value_counts()
    d = frames["Support"]
    totals = (
        d[(d.period == "Test") & (d.refresh_h == 6)]
        .groupby(["panel", "window"])
        .eligible_cases.sum()
    )
    setup(
        ws,
        [12, 15, 15, 15, 15, 15, 15, 15],
        "Hospital electricity demand   /   Forecasting totals and extremes",
        "Study plan for individual sites and meters. Start with the next complete day at 16:30. Keep the forecast for the next 24 hours separate. All counts below measure data availability.",
        SEA,
    )

    def line(i, label, body):
        bg = SKY if i % 2 else WHITE
        ws.row_dimensions[i].height = 36
        write(ws, i, 1, 2, label, bg, SEA, 11, True)
        write(ws, i, 3, 8, body, bg)

    def band(i, title):
        ws.row_dimensions[i].height = 25
        write(ws, i, 1, 8, title, SEA, WHITE, 11, True)

    band(4, f"Run order     /     {sum(stages)} design rows across five stages")
    for j, (label, desc) in enumerate(
        [
            (
                "Direct forecasts",
                "Score the archived calendar forecasts for 77 sites. Reuse 72 identical histories and run the 12 other meters separately.",
            ),
            (
                "Benchmarks",
                "Compare direct forecasts with weekly references, local models and daily series. Check how much recent readings contribute.",
            ),
            (
                "Footfall",
                "Compare issued temperature with and without released visit counts and a seven-day delay on 31 sites in 2024.",
            ),
            (
                "Elapsed time",
                "Forecast each 24-hour block through hour 168 and the entire first 72 and 168 hours. New direct forecasts are required.",
            ),
            (
                "Full history",
                "Describe frozen Chronos-3 forecasts on all usable issues. Reuse test forecasts on shared dates. Keep this table separate from test comparisons.",
            ),
        ],
        1,
    ):
        line(j + 4, f"{j}   {label}   ({stages[str(j)]})", desc)
    band(11, "Usable test cases at six-hour refresh     /     Before checking model availability")
    for c, t in zip(
        (1, 3, 5, 7),
        ("Panel", "Calendar days 1–7", "Elapsed days 1–7", "72 h and 168 h windows*"),
        strict=True,
    ):
        write(ws, 12, c, c + 1, t, PALE, SEA, 11, True)
    ws.row_dimensions[12].height = 29
    for i, name in enumerate(("Sites", "Meters", "Visits"), 13):
        bg = SKY if i % 2 else WHITE
        write(ws, i, 1, 2, name, bg, NAVY, 11, True)
        for c, window in zip((3, 5, 7), ("Calendar", "Elapsed", "Cumulative"), strict=True):
            write(ws, i, c, c + 1, int(totals[name, window]), bg, NAVY, 11, False, "right")
        ws.row_dimensions[i].height = 22
    write(
        ws,
        16,
        1,
        8,
        "* Each window has an energy total, a maximum and a minimum. The same observations recur across schedules and panels. Never add their counts.",
        WHITE,
        RUST,
        10,
    )
    ws.row_dimensions[16].height = 28
    band(17, "How to use the tables")
    line(
        18,
        "Matrix",
        "Filter the experiment list by stage, population, method and inputs. Each ID denotes a design row. Several rows can share one model pass.",
    )
    line(
        19,
        "Targets and Windows",
        "Check the units, tail events and half-hour indices. Calendar day seven always extends past 168 hours from issue.",
    )
    line(
        20,
        "Support and By issue",
        "Check denominators by lead and schedule, then by issue time. The 12 additional meters are a subset of the 84 meters.",
    )
    line(
        21,
        "Scoring",
        "Report CRPS with 95% block intervals where supported, median MAE, bias, coverage and width. See the accompanying README for the full protocol.",
    )
    ws.freeze_panes = "A4"
    ws.page_setup.fitToHeight = 1


def workbook(frames, path):
    wb = Workbook()
    wb.properties.title = "Hospital electricity demand | Aggregate experiment plan"
    wb.properties.creator = "Hospital electricity demand study"
    ws = wb.active
    ws.title = "Overview"
    overview(ws, frames)
    for name, df in frames.items():
        title, note, headers, widths, freeze, hue = SHEETS[name]
        ws = wb.create_sheet(name)
        setup(ws, widths, title, note, hue)
        assert len(headers.split("|")) == len(widths) == len(df.columns)
        for i, k in enumerate(headers.split("|"), 1):
            write(ws, 4, i, i, k, hue, WHITE, 10, True)
        ws.row_dimensions[4].height = 29
        ws.freeze_panes = freeze
        ws.print_title_rows = "1:4"
        ws.auto_filter.ref = f"A4:{col(len(widths))}{4 + len(df)}"
        for r, values in enumerate(df.itertuples(index=False, name=None), 5):
            ws.row_dimensions[r].height = 25 if name == "Matrix" else 23
            for c, (key, v) in enumerate(zip(df.columns, values, strict=True), 1):
                bg = WHITE if r % 2 else SKY
                ink = NAVY
                align = "right" if isinstance(v, (int, float)) else "left"
                if key == "within_168h":
                    v = "Yes" if v else "No"
                    if v == "No":
                        bg, ink = "FDEFE6", RUST
                elif key == "stage":
                    bg, ink = PALE, SEA
                    v = int(v)
                    align = "center"
                elif key == "eligible_cases":
                    ink = SEA
                write(ws, r, c, c, v, bg, ink, 10, key in ("stage", "id", "eligible_cases"), align)
    wb.save(path)
    check = load_workbook(path)
    assert check.sheetnames == ["Overview", *frames]
    for name, df in frames.items():
        assert check[name].max_row == len(df) + 4
        assert check[name].auto_filter.ref.endswith(str(len(df) + 4))
    check.close()
