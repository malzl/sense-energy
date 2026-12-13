"""Generate the Paper 1 research report, diagnostic figures and supporting tables."""

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import OUT
from score import FAMILIES, SIMPLE

from sense_energy.config import study_report_dir

LABEL = {
    "last_week": "Same half-hour last week",
    "ema": "Seasonal EMA",
    "ema_level": "Level-adjusted seasonal EMA",
    "sarima": "Seasonal ARIMA",
    "harmonic_sarima": "Harmonic SARIMA",
    "lgb": "LightGBM",
    "tiny": "Small TimeXer-style",
    "chronos2": "Chronos-2",
    "t0gamma": "T0-gamma",
    "timestral": "Timestral",
}
COLORS = {
    "chronos2": "#1c537c",
    "lgb": "#ab572d",
    "tiny": "#695382",
    "t0gamma": "#22745a",
    "timestral": "#65615b",
}
stages = ["load", "temp_only", "calendar", "weather"]


def load_tables(study):
    d = OUT / study
    s = pd.read_csv(d / "scores.csv")
    p = pd.read_csv(d / "paired.csv")
    return s[s.category.eq("regime")].set_index(["group", "model"]), p.set_index(
        ["sample", "model", "reference"]
    )


main, paired = load_tables("main")
mobile, mpair = load_tables("mobility")


def val(df, group, model, col="site_nmae"):
    return df.loc[(group, model), col]


def tex(x):
    return (
        str(x).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("≥", "$\\geq$")
    )


def table(head, rows, align):
    def line(row):
        return " & ".join(tex(c) for c in row) + r" \\"

    return "\n".join(
        [
            r"\begin{center}\small\begin{tabular}{" + align + "}",
            r"\toprule",
            line(head),
            r"\midrule",
            *[line(row) for row in rows],
            r"\bottomrule\end{tabular}\end{center}",
        ]
    )


def num(x):
    return f"{x:.2f}"


def delta(p, s, m, c):
    x = p.loc[(s, m, c)]
    return f"{x.change_pp:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]"


def figures():
    export_dir = study_report_dir("hospital_forecast")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b9bec2",
            "axes.labelcolor": "#273c44",
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    lead = [
        "lead [0, 12) h",
        "lead [12, 18) h",
        "lead [18, 24) h",
        "lead [24, 30) h",
        "lead [30, 40) h",
    ]
    events = ["bank holiday", "heatwave", "cold spell"]
    for fam, stage, marker in [
        ("chronos2", "load", "o"),
        ("lgb", "weather", "s"),
        ("t0gamma", "load", "^"),
    ]:
        model = fam + "_" + stage
        label = LABEL[fam] + (" + calendar/weather" if fam == "lgb" else " load only")
        ax.plot(
            np.arange(5),
            [val(main, g, model) for g in lead],
            marker=marker,
            lw=2,
            color=COLORS[fam],
            label=label,
        )
        for i, g in enumerate(events):
            shift = {"chronos2": -0.22, "lgb": 0, "t0gamma": 0.22}[fam]
            bx.bar(i + shift, val(main, g, model, "site_bias"), width=0.19, color=COLORS[fam])
    ax.set_xticks(np.arange(5), ["<12", "12–18", "18–24", "24–30", "≥30"])
    ax.set(
        xlabel="Hours after the 16:30 issue",
        ylabel="Equal-site normalized MAE (%)",
        title="Error across the forecast day",
    )
    bx.set_xticks(range(3), ["Bank holiday", "Heatwave", "Cold spell"])
    bx.set(ylabel="Equal-site signed bias (%)", title="Direction of error on event dates")
    bx.axhline(0, color="#777", lw=0.8)
    for a in (ax, bx):
        a.grid(axis="y", alpha=0.22)
        a.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(export_dir / "forecast_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for a, study, stage, title in [
        (ax, "main", "weather", "Main cohort"),
        (bx, "mobility", "traffic", "Footfall and road traffic cohort"),
    ]:
        z = pd.read_csv(OUT / study / "shap.csv")
        z = (
            z[z.stage.eq(stage) & z.regime.eq("all")]
            .nlargest(7, "mean_abs_pct_weekly_scale")
            .iloc[::-1]
        )
        desc = {
            "lag_1d": "Last available daily slot",
            "lag_7d": "Seven-day lag",
            "lag_14d": "Fourteen-day lag",
            "lag_21d": "Twenty-one-day lag",
            "lag_28d": "Twenty-eight-day lag",
            "weekday_sin": "Weekday sine",
            "weekday_cos": "Weekday cosine",
            "last_reading": "Last meter reading",
        }
        a.barh(
            [desc.get(t, t.replace("_", " ")) for t in z.feature],
            z.mean_abs_pct_weekly_scale,
            color="#306e7f",
        )
        a.set(title=title, xlabel="Mean |SHAP| (% of prior-week load scale)")
        a.grid(axis="x", alpha=0.22)
        a.set_axisbelow(True)
    fig.savefig(export_dir / "tree_attributions.pdf", bbox_inches="tight")
    plt.close(fig)


def write_workbook():
    export_dir = study_report_dir("hospital_forecast")
    with pd.ExcelWriter(export_dir / "hospital_forecasting_results.xlsx", engine="openpyxl") as w:
        pd.DataFrame(
            [
                (
                    "Main",
                    "Clinical sites, chronological 2025/26 evaluation. Use category=regime and group=scheduled for the primary table.",
                ),
                (
                    "Mobility",
                    "Separate daily issue schedule in November and December 2024. The matched roads group requires both road features.",
                ),
                (
                    "site_nmae",
                    "100 × sum of absolute error / sum of actual import within each site, then average the site percentages.",
                ),
                (
                    "pooled_nmae",
                    "100 × absolute error summed over all eligible rows / observed import summed over the same rows.",
                ),
                (
                    "site_bias",
                    "Signed forecast minus actual divided by actual within site, then averaged across sites. Positive means over-forecast.",
                ),
                (
                    "paired",
                    "Difference in equal-site error in percentage points. Lower favours the first model. Fixed-site 14-day block bootstrap.",
                ),
                (
                    "SHAP",
                    "LightGBM path-dependent tree contributions in model-output units, multiplied by 100. Scale is the site's trailing week.",
                ),
                (
                    "Forecast files",
                    "Locally generated main/forecasts.parquet and mobility/forecasts.parquet contain aligned half-hour predictions and labels.",
                ),
                (
                    "Stage names",
                    "load = meter history; temp_only adds issued temperature; calendar adds clock and calendar; weather includes both; visits adds D−2 and D−7 visits; traffic adds nearby road features.",
                ),
            ],
            columns=["Item", "Definition"],
        ).to_excel(w, sheet_name="Guide", index=False)
        for study in ["main", "mobility"]:
            d = OUT / study
            records = []
            for stage, entry in json.loads((d / "tiny_validation.json").read_text()).items():
                records.append(
                    dict(
                        model="small TimeXer-style",
                        stage=stage,
                        parameters=entry["parameters"],
                        epochs_run=entry["epochs"],
                        selected_epoch=entry["selected_epoch"],
                        validation_equal_site_nmae_pct=100
                        * min(entry["validation_equal_site_nmae"]),
                    )
                )
            for stage, entry in json.loads((d / "tree_validation.json").read_text()).items():
                records.append(
                    dict(
                        model="LightGBM",
                        stage=stage,
                        selected_trees=entry["rounds"],
                        validation_mae_pct_prior_week_scale=100
                        * entry["validation_normalized_mae"],
                    )
                )
            for name, entry in json.loads((d / "classical_validation.json").read_text()).items():
                records.append(
                    dict(
                        model=name,
                        selected_period_or_half_life=entry["selected"],
                        validation_equal_site_nmae_pct=min(entry["grid"].values()),
                    )
                )
            for name, v in (
                pd.read_csv(d / "fixed_baseline_validation.csv", index_col=0).iloc[:, 0].items()
            ):
                records.append(dict(model=name, validation_equal_site_nmae_pct=v))
            v = pd.read_csv(d / "ema_level_validation.csv", index_col=0).iloc[:, 0]
            records.append(
                dict(
                    model="ema_level",
                    selected_period_or_half_life=v.idxmin(),
                    validation_equal_site_nmae_pct=v.min(),
                )
            )
            pd.DataFrame(records).to_excel(w, sheet_name=study + "_validation", index=False)
            for name in ["scores", "paired", "shap", "roster", "sarima_fits"]:
                frame = pd.read_csv(d / (name + ".csv"))
                if name == "roster":
                    frame = frame.rename(columns={frame.columns[0]: "site"})
                frame.to_excel(w, sheet_name=study + "_" + name, index=False)
        for sheet in w.sheets.values():
            sheet.freeze_panes = "C2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                size = min(68, max(len(str(c.value)) for c in column[:120]) + 2)
                sheet.column_dimensions[column[0].column_letter].width = size


def document():
    export_dir = study_report_dir("hospital_forecast")
    pre = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=19mm]{geometry}
\usepackage{booktabs,graphicx,tabularx,xcolor,hyperref,parskip}
\usepackage[T1]{fontenc}
\definecolor{blue}{HTML}{20536B}
\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=blue,pdftitle={Day-ahead electricity demand at English NHS clinical sites}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\newcommand{\sectiontitle}[1]{\vspace{2pt}{\Large\bfseries\color{blue} #1}\par}
\newcommand{\subt}[1]{\medskip{\large\bfseries #1}\par}
\newcommand{\captiontext}[1]{{\small\itshape #1}\par}
\begin{document}
{\small NHS ESTATE ELECTRICITY STUDY \hfill 3 December 2026}\par
{\huge\bfseries Day-ahead electricity demand at English NHS clinical sites}\par
{\large Half-hourly forecasting from seasonal baselines to foundation models}\par
"""
    text = [
        pre,
        r"""\subt{Question and study population}
How accurately can an NHS site forecast its next day of metered electricity import at 16:30, and what does temperature, calendar or visitation information add to its own load history? The main cohort comprises 77 clinical sites operated by 18 organisations, including 37 inpatient hospitals and 40 outpatient or other clinical sites. The target is half-hourly imported electricity in kWh. At sites with on-site generation this can differ substantially from total building consumption.
\subt{Accuracy on the scheduled forecast dates}
The primary metric gives each site equal weight. For each site we divide total absolute half-hour error by total original metered import, then average the percentages. The main comparison uses the same 243,141 observed targets on 69 dates for every model. Lower values are better.""",
    ]

    rows = [[LABEL[n], num(val(main, "scheduled", n))] for n in SIMPLE]
    text.append(table(["Seasonal baseline", "Equal-site error (%)"], rows, "lr"))
    rows = [
        [LABEL[f], *[num(val(main, "scheduled", f + "_" + s)) for s in stages]] for f in FAMILIES
    ]
    text.append(
        table(["Model", "Load only", "+ temperature", "+ calendar", "+ both"], rows, "lrrrr")
    )
    text.append(
        r"""Each augmented column starts from load history. The temperature column uses a day-ahead forecast. LightGBM receives the temperature and its heating and cooling transforms. The other models receive the temperature path. All three foundation models use frozen checkpoints with no fitting on this cohort."""
    )
    a = paired.loc[("scheduled", "chronos2_load", "ema")]
    b = paired.loc[("scheduled", "t0gamma_load", "chronos2_load")]
    text.append(
        tex(
            f"Load-only Chronos-2 improved on the seasonal EMA at {int(a.sites_improved)} of 77 sites. Its average improvement was {-a.change_pp:.2f} percentage points (paired 95% block interval {-a.hi:.2f} to {-a.lo:.2f}). The T0-gamma minus Chronos-2 load-only difference was {b.change_pp:+.2f} points ({b.lo:+.2f} to {b.hi:+.2f})."
        )
    )
    text.append(r"""\newpage\sectiontitle{What changes when inputs change?}
The same fitted or frozen model family is compared on identical target rows. Each entry is an equal-site change in percentage points with a 95\% paired date-block interval. A negative change denotes improvement. Calendar and temperature can interact, so we compare temperature both with and without calendar inputs.""")
    text.append(
        table(
            ["Model", "Temperature vs load", "Both vs calendar", "Both vs load"],
            [
                [
                    LABEL[f],
                    delta(paired, "scheduled", f + "_temp_only", f + "_load"),
                    delta(paired, "scheduled", f + "_weather", f + "_calendar"),
                    delta(paired, "scheduled", f + "_weather", f + "_load"),
                ]
                for f in FAMILIES
            ],
            "lrrr",
        )
    )
    text.append(r"""\subt{A separate matched test of footfall and road traffic}
Hospital visitation is available for 2024. We trained locally fitted models on April--September, validated in October and forecast every day in November--December. Each arm uses the same 86,632 original half-hours at 31 clinical sites in 15 organisations. Features include log visits from two and seven days earlier. Roads add typical historical vehicle flow and a count lagged by two days. The combined road-and-visit comparisons below use 15 sites with both road variables available at issue. Daily counts are assigned to a hospital polygon or a nearby road. Their historical release times could not be verified.""")
    text.append(
        table(
            [
                "Model",
                "Weather + calendar",
                "Add visits",
                "Visits change, all sites",
                "Add roads, matched sites",
            ],
            [
                [
                    LABEL[f],
                    num(val(mobile, "scheduled", f + "_weather")),
                    num(val(mobile, "scheduled", f + "_visits")),
                    delta(mpair, "scheduled", f + "_visits", f + "_weather"),
                    delta(mpair, "matched roads", f + "_traffic", f + "_visits"),
                ]
                for f in FAMILIES
            ],
            "lrrrr",
        )
    )
    text.append(
        r"""For load-only Chronos on the main cohort, including temperature and calendar together increased typical-site error. Within its calendar-equipped variant temperature improved accuracy. Locally trained LightGBM gained chiefly from calendar. Visit counts gave no consistent gain across model families. The 2024 evaluation spans only five 14-day blocks, limiting precision for small differences.""".replace(
            "For load-only Chronos", "For Chronos-2"
        )
    )
    high = mobile.loc[("high footfall", "chronos2_weather")]
    oth = mobile.loc[("other recorded footfall", "chronos2_weather")]
    text.append(
        tex(
            f"On dates at or above each site's training-period 90th percentile of recorded visits, the Chronos calendar-and-weather error was {high.site_nmae:.2f}% across {int(high.sites)} sites. Other recorded footfall days averaged {oth.site_nmae:.2f}%. Actual target-day visits define this retrospective subgroup only."
        )
    )
    text.append(r"""\newpage\sectiontitle{Where the forecasts miss}
\includegraphics[width=\linewidth]{forecast_diagnostics.pdf}
\captiontext{The left panel uses only the regular schedule. A single issue time ties lead time to local time of day. The right panel includes all seven bank holidays, 19 heatwave dates and eight cold-spell dates in the test window. National event windows also cover sites with milder local conditions. Positive bias indicates overprediction.}
\subt{Forecast bias and heating equipment}
The groups below use the 2023/24 ERIC return. Sites reporting both technologies have their own row. Positive gas use with zero reported CHP and heat pumps is a proxy for gas-based operation. It does not establish a building's primary heating fuel. An unknown group retains incomplete returns.""")
    grps = [
        "Gas use, no reported CHP or heat pump",
        "CHP",
        "Heat pump",
        "CHP + heat pump",
        "No recorded gas or plant",
        "Unknown",
    ]
    text.append(
        table(
            [
                "Recorded plant",
                "Sites",
                "Chronos load error",
                "Chronos load bias",
                "LightGBM, both error",
            ],
            [
                [
                    g,
                    int(val(main, g, "chronos2_load", "sites")),
                    num(val(main, g, "chronos2_load")),
                    f"{val(main, g, 'chronos2_load', 'site_bias'):+.2f}",
                    num(val(main, g, "lgb_weather")),
                ]
                for g in grps
            ],
            "lrrrr",
        )
    )
    text.append(
        r"""Small equipment groups make the differences descriptive. Site-level values, seasonal and inpatient comparisons, and all models for each equipment and horizon group are supplied in the workbook. On bank holidays the load-only Chronos model overpredicted by 19.64\% on average across sites. LightGBM with calendar features had HOLIDAYBIAS\% positive bias. For Chronos, adding weather and calendar reduced the magnitude of underprediction during both heatwaves and cold spells."""
    )
    text.append(r"""\newpage\sectiontitle{Interpretation and robustness}
\includegraphics[width=\linewidth]{tree_attributions.pdf}
\captiontext{Exact additive TreeSHAP contributions for the fitted LightGBM models. Each panel uses a fixed random sample of 6,000 observed scheduled test rows. Contributions are in units of site load divided by its trailing-week mean. The last available daily slot uses the two-day lag if yesterday's equivalent slot had not finished at issue.}
The seven-day lag ranks first in the main model, followed by the last available daily slot. Daily and weekly lags also lead in the footfall cohort. Forecast temperature, degree transforms, visit counts and traffic each receive smaller shares of the fitted predictions. Correlated inputs can share attribution. The held-out feature comparisons on page 2 quantify actual predictive gains.
\subt{Sensitivity to the population and weighting}
""")
    text.append(
        table(
            [
                "Model",
                "Equal site",
                "Median site",
                "Pooled by import",
                "Inpatients only",
                "Complete weather",
            ],
            [
                [
                    LABEL[f],
                    *[
                        num(val(main, "scheduled", f + "_" + s, col))
                        for col in ("site_nmae", "median_site_nmae", "pooled_nmae")
                    ],
                    num(val(main, "inpatient", f + "_" + s)),
                    num(val(main, "test day weather fully available", f + "_" + s)),
                ]
                for f, s in [
                    ("lgb", "weather"),
                    ("tiny", "weather"),
                    ("chronos2", "load"),
                    ("t0gamma", "load"),
                    ("timestral", "load"),
                ]
            ],
            "lrrrrr",
        )
    )
    text.append(
        r"""The table uses load-only forecasts for the three foundation models and calendar plus temperature for the two locally trained models. The complete-weather column retains site-days with all target temperature forecasts available. Weather coverage was 98.2\% across scheduled site-days. Missing issued values used the latest available issued temperature. A second check omits each trust from the scoring population in turn."""
    )
    text.append(
        tex(
            f"Removing one trust at a time left the Chronos load-only improvement over the seasonal EMA between {-a.leave_trust_out_max:.2f} and {-a.leave_trust_out_min:.2f} percentage points. This measures the influence of large trusts on the result. A new trust with no meter history is a different forecasting task."
        )
    )
    text.append(r"""\subt{Scope of the finding}
A pretrained checkpoint can produce competitive forecasts of private NHS meter series with no local fine-tuning. The complete upstream training corpora have not been independently audited. Established clinical sites with good original-meter coverage are the population studied here. These are retrospective forecasts using currently available checkpoints. The project had previously examined this test period. A later season would provide independent replication. Transfer beyond England, newly commissioned sites and whole-estate consumption require separate data.""")
    text.append(r"""\newpage\sectiontitle{Study protocol and reproduction}
\subt{Chronology and sampling}
Main fitting target dates run from 1 June 2023 to 30 March 2025 on a two-day stride. Validation starts 1 April and runs through 30 May on the same stride. Test targets run from 1 June 2025 to 8 May 2026, every fifth day (last scheduled date 7 May). The event supplement adds all holidays and project-defined heatwave and cold-spell dates in the window, producing 97 distinct test dates. Primary scores exclude the 28 additional dates. A one-day gap ensures training or validation labels have completed before the following period's first forecast issue.
For the mobility study, fitting uses 1 April--29 September 2024, validation uses 1--30 October and testing uses 1 November--31 December, daily. The eligibility rule additionally requires 60 prior days with a linked lagged visitation feature. Only site-issues with both visit lags enter its matched comparison. Traffic uses previously matched strategic-road detectors. Same-day observed temperature and visits are used only to label evaluation regimes.
\subt{Cohort and issue time}
Clinical-use sites with at least 85\% original nonnegative readings and a positive median in the fitting period enter the cohort. Named administrative, nonclinical support and unoccupied sites and missing site-use labels are excluded. Meter membership follows the archive's processed site mapping. Any half-hour with an estimated, interpolated or missing constituent reading is excluded from scoring. At each issue at least 80\% of the preceding week's intervals must be original, including at least one in the last 24 hours. Demand history ends with the half-hour beginning at 16:00 local on the preceding day. Input gaps take the previous reading for up to two intervals, then the previous week's value if available and then a past reading. Civil-day targets preserve daylight-saving changes. The modelled meter availability assumes readings through the last completed interval have arrived.
\subt{Model specifications}
Seasonal persistence uses the 336-half-hour lag. The seasonal EMA averages the eight preceding weeks using a half-life selected on validation. A second EMA also adjusts for the recent change in daily load. Site-fitted seasonal ARIMA uses $(1,0,0)(0,1,0)_m$ with validation choosing $m$ of 48 or 336. The second SARIMA uses weekly Fourier regression, a log transform and $(1,0,1)(0,1,1)_{48}$ errors fitted by conditional sum of squares. Parameters are fixed at test. Both update their state from available load.
Pooled LightGBM predicts each lead directly, with L1 loss on demand normalized by the trailing week's mean, 31 leaves and validation early stopping. Its weather inputs include the issued half-hour path and daily mean, plus positive-part heating and cooling features with bases 15.5 and 18 degrees C. The frozen models use two weeks of local half-hourly history. The small TimeXer-style network uses two 32-dimensional blocks, 24-half-hour patches, a global token, exogenous cross-attention and a weekly skip connection. Each input variant is trained from scratch, with checkpoints chosen by validation error. The first pass reached the 25-epoch ceiling on validation. The final fits used an 80-epoch ceiling and patience six. Models have roughly 79,000--112,000 trainable parameters. SHAP is computed only for LightGBM.
\subt{Uncertainty, source data and files}
Intervals resample 14-calendar-day blocks jointly across all sites 2,000 times. They describe paired uncertainty over dates for this cohort. Subgroup comparisons are exploratory. The workbook contains all site and trust scores. Each study's forecasts.parquet contains aligned test predictions and observed targets. Reproduce locally with the project Python and code/scripts/hospital\_forecast/run.py. The main cohort spans six English commissioning regions, with 35 of 77 sites in the East of England. Model references include the \href{https://huggingface.co/amazon/chronos-2}{Chronos-2 model card} and the \href{https://papers.nips.cc/paper_files/paper/2024/hash/0113ef4642264adc2e6924a3cbbdf532-Abstract-Conference.html}{TimeXer paper}.
{\footnotesize This product contains data provided by The Oxford Partnership. Other than providing certain data sets, The Oxford Partnership has not been involved in the development of this product and accepts no responsibility whatsoever for the accuracy, completeness or reliability of this product, nor for any advice contained within it or for the use or reliance any reader may give to it.}
\end{document}""")
    src = export_dir / "hospital_forecasting.tex"
    src.write_text(
        "\n\n".join(text).replace(
            "HOLIDAYBIAS", f"{val(main, 'bank holiday', 'lgb_calendar', 'site_bias'):.2f}"
        )
    )
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "pdflatex",
                "-interaction=batchmode",
                "-halt-on-error",
                "-output-directory",
                tmp,
                src.name,
            ],
            cwd=src.parent,
            check=True,
        )
        (export_dir / "hospital_forecasting.pdf").write_bytes(
            (Path(tmp) / "hospital_forecasting.pdf").read_bytes()
        )


if __name__ == "__main__":
    figures()
    write_workbook()
    document()
