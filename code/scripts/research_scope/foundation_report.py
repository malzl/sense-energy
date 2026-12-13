"""Build the model-comparison supplement from scored runs, using the system LaTeX installation."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from sense_energy.config import REPORTS_DIR, study_report_dir

OUT = REPORTS_DIR / "foundation_comparison"
NAMES = {
    "timestral": "Timestral",
    "t0gamma": "T0-gamma",
    "chronos2": "Chronos-2",
    "chronos": "Chronos-2",
    "t0beta": "T0-beta",
}


def table(head, rows):
    def escape(x):
        return str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    line = r" \\" + "\n"
    return (
        r"\begin{center}\small\begin{tabular}{l"
        + "r" * (len(head) - 1)
        + "}\\toprule\n"
        + " & ".join(map(escape, head))
        + line
        + r"\midrule"
        + "\n"
        + "".join(" & ".join(map(escape, row)) + line for row in rows)
        + r"\bottomrule\end{tabular}\end{center}"
    )


def read(path):
    return json.loads(path.read_text())


def fmt(x):
    return f"{x:.2f}"


def run():
    from plot_foundation_activity import run as plot_activity

    transfer = (
        pd.read_csv(OUT / "transfer_summary.csv")
        .query("scope=='all'")
        .pivot(index="method", columns="metric", values="estimate")
    )
    rows = []
    for m in ("chronos", "timestral", "t0gamma"):
        for w in (2, 6, 12):
            r = transfer.loc[f"{m}_{w}w"]
            rows.append(
                [
                    NAMES[m],
                    w,
                    *map(
                        fmt,
                        [
                            r.site_nmae_pct,
                            r.peak_nmae_pct,
                            r.timing_mae_hours,
                            r.battery_captured_pct,
                        ],
                    ),
                ]
            )
    body = [
        r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern,booktabs,graphicx,xcolor,hyperref}
\definecolor{teal}{HTML}{006E73}\hypersetup{colorlinks=true,urlcolor=teal}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\raggedbottom
\begin{document}
{\LARGE\bfseries How much local electricity history does a new NHS trust need?}\par
{\large Chronos-2 and its frozen comparators across 23 English NHS trusts}\par
\textbf{Finding.} The largest gain in site forecast accuracy occurred between two and six weeks of local history for each model. The benefit of the next six weeks depended on the model and outcome. Timestral continued to improve in both site accuracy and battery dispatch. T0-gamma reached almost its twelve-week battery value by week six.
\section*{Transfer to a held-out trust}
The fixed roster contained 121 sites. Forecasts used readings completed by 16:30 London time on the day before each sampled target date from January 2025 to May 2026. Each site's history was restricted anew at every issue. Chronos-2 was the primary model. T0-gamma and Timestral were frozen comparators. Each model forecast sites independently. Recipient trusts were excluded from interval calibration. All three models supplied their median for scoring and dispatch.""",
        table(
            [
                "Model",
                "Weeks",
                "Site error (%)",
                "Peak size error (%)",
                "Timing error (h)",
                "Peak cut captured (%)",
            ],
            rows,
        ),
        r"""Site error is each site's absolute half-hour error divided by its demand, averaged across sites. Size and timing refer to the daily maximum of summed site forecasts and loads, averaged across trusts. The battery outcome is the share of total kW peak reduction attainable with perfect forecasts and the same simulated batteries. The common sample contains 537,889 site half-hours, 1,363 complete trust-days and 10,724 complete battery site-days.

At twelve weeks T0-gamma and Timestral differed by $-0.02$ percentage points in site error (paired 95\% interval $-0.11$ to $+0.06$). At six weeks T0-gamma improved on Chronos-2 by 0.18 points (trust-only interval 0.07 to 0.37). Resampling both trusts and six-origin blocks of dates gave an interval from $-0.02$ to $+0.51$ for that improvement. Timestral gained a further 1.18 points of battery capture from six to twelve weeks (0.22 to 1.88). T0-gamma's corresponding gain was 0.05 points ($-0.51$ to $+0.68$). Intervals use 2,000 paired percentile resamples of whole trusts. Comparisons are exploratory and intervals are unadjusted for the number of comparisons.

At six weeks the simple historical weekday ceiling captured 36.82\% of the attainable cut. Timestral gained 9.60 percentage points (7.25 to 11.72), and T0-gamma gained 10.76 (7.98 to 12.94). Each improved on the historical ceiling in 21 of 23 trusts.

At six weeks the direct trust-peak comparator gave 15.99\% size error and 2.05 h timing error. T0-gamma gave 11.58\% and 2.00 h. The four trusts wholly absent from the original benchmark contributed only 23 sites. Their six-week site errors were 14.16\% (T0-gamma), 14.34\% (Timestral) and 14.37\% (Chronos-2). Their respective battery captures were 42.08\%, 42.13\% and 41.47\%.
\newpage
\section*{How performance changes with the available meter history}
\includegraphics[width=\linewidth]{transfer_models.pdf}
The first four panels show matched point estimates. The final two show paired differences against Chronos-2 with 95\% trust-cluster intervals. Lower values favour the new model for error and higher values favour it for battery capture.

\textbf{Interval calibration.} On each history window's eligible held-out site-days, the native 80\% intervals at six weeks covered 80.21\% of observations for Timestral and 79.31\% for T0-gamma, averaged equally over sites. Calibrating symmetric intervals using errors from other trusts gave 78.06\% and 78.45\%, respectively. The donor-calibrated coverage at twelve weeks reached 79.46\% and 80.00\%.

\textbf{Scope of the publication claim.} The two model repositories were created in October 2026, after the final May 2026 evaluation issue. This is a retrospective simulation of adding a trust. Meter delivery timestamps and model pretraining overlap with the estate are unverified. The result supports a history-budget sensitivity under a frozen evaluation protocol. The four additional trusts provide a small check on how far that result travels. A prospective trust with a recorded first issue would test the operational claim.
\newpage
\section*{Day-ahead benchmark on the original 91 sites}
The benchmark used 69 origins from June 2025 to May 2026 and six weeks of history. The models share sites, issue times and observed scoring targets. IFS runs include archived forecast weather, calendar, price and network forecasts. ERA5 runs use realised weather as a retrospective upper-bound experiment. The newer models use their medians. The original Chronos-2 benchmark used its stored point output. The distribution score approximates CRPS on nine quantiles, in kWh per half-hour.""",
    ]
    scores = pd.read_csv(OUT / "benchmark_site_pooled.csv")
    rows = []
    for r in scores.itertuples():
        base, *suffix = r.model.split("_")
        rows.append(
            [
                NAMES[base],
                {"ifs": "IFS", "era5": "ERA5"}.get("".join(suffix), "History"),
                fmt(100 * r.nmae),
                fmt(r.crps_q),
                fmt(100 * r.coverage_80),
            ]
        )
    body.append(
        table(["Model", "Inputs", "Site error (%)", "Quantile CRPS", "80% coverage (%)"], rows)
    )
    hierarchy = []
    for level in ("meter", "site", "trust", "region", "total"):
        path = OUT / f"benchmark_{level}_pooled.csv"
        if not path.exists():
            continue
        z = pd.read_csv(path).set_index("model")
        for suffix in ("", "_ifs"):
            keys = [m + suffix for m in ("chronos2", "timestral", "t0gamma")]
            if all(k in z.index for k in keys):
                hierarchy.append(
                    [
                        level,
                        "IFS" if suffix else "History",
                        int(z.loc[keys[0], "sites"]),
                        *[fmt(100 * z.loc[k, "nmae"]) for k in keys],
                    ]
                )
    if hierarchy:
        body.extend(
            [
                r"\subsection*{Direct forecasts at each level}",
                table(
                    ["Level", "Inputs", "Series", "Chronos-2 (%)", "Timestral (%)", "T0-gamma (%)"],
                    hierarchy,
                ),
            ]
        )
    body.append(r"\newpage\section*{Mobility, traffic and road collisions}")
    rows = []
    for m in ("timestral", "t0gamma"):
        p = OUT / f"{m}_visitor_origins.json"
        if p.exists():
            z = read(p)
            d = z["daily"]["contrasts"]["mobility_minus_site_weather"]
            rows.append(
                [
                    NAMES[m],
                    "Daily import",
                    z["daily"]["scored_site_days"],
                    fmt(d["nmae_pp"]),
                    " to ".join(map(fmt, d["paired_date_block_95_pp"])),
                ]
            )
            d = z["daily"]["contrasts"]["mobility_minus_uniform"]
            rows.append(
                [
                    NAMES[m],
                    "Visits vs uniform weather",
                    z["daily"]["scored_site_days"],
                    fmt(d["nmae_pp"]),
                    " to ".join(map(fmt, d["paired_date_block_95_pp"])),
                ]
            )
            d = z["curves"]["metrics"]["battery_cut_captured_pct"]
            rows.append(
                [
                    NAMES[m],
                    "Attainable battery cut",
                    z["curves"]["site_days"],
                    fmt(d["mobility_minus_site"]),
                    " to ".join(map(fmt, d["paired_date_block_95"])),
                ]
            )
        p = OUT / f"{m}_overlap_footfall.json"
        if p.exists():
            z = read(p)
            d = z["paired_differences"]["overlap_lag_minus_equal_lag"]
            rows.append(
                [
                    NAMES[m],
                    "Daily visits",
                    z["destination_days"],
                    fmt(d["estimate_pp"]),
                    " to ".join(map(fmt, d["ci95_pp"])),
                ]
            )
    if rows:
        body.extend(
            [
                r"Visitor-origin weights are fixed at their 2024 values. For post-2024 electricity and battery outcomes the comparator uses local weather alone and the intervention adds origin-weighted IFS weather. For daily visits the contrast compares weighting the three other venues by origin overlap versus weighting them equally. The May--December 2024 visit test is retrospective because its overlap weights use the full calendar year. Intervals resample 14-day blocks synchronously across sites.",
                table(
                    ["Model", "Outcome", "Site-days", "Difference (pp)", "Paired 95% interval"],
                    rows,
                ),
            ]
        )
    rows = []
    for m in ("timestral", "t0gamma"):
        for w in ("none", "ifs"):
            p = OUT / f"traffic_{m}_{w}.json"
            if p.exists():
                z = read(p)["webtris"]
                d = z["paired_contrasts"]["direct_past_minus_archived"]
                rows.append(
                    [
                        NAMES[m],
                        "History" if w == "none" else "IFS",
                        z["sites"],
                        z["site_days"],
                        fmt(d["difference_pp"]),
                        " to ".join(map(fmt, d["ci95_pp"])),
                    ]
                )
    if rows:
        body.extend(
            [
                r"\subsection*{Historical road flow and next-day import}Change in daily error after adding a direct traffic update to the energy forecast. Positive differences indicate higher error. The strongest temporal test uses only earlier same-weekday traffic at the matched National Highways detector.",
                table(
                    [
                        "Model",
                        "Inputs",
                        "Sites",
                        "Site-days",
                        "Difference (pp)",
                        "Paired 95% interval",
                    ],
                    rows,
                ),
            ]
        )
    rows = []
    for p in sorted(OUT.glob("collisions_*.json")):
        m, w = p.stem.split("_")[1:]
        z = read(p)["results"]["within_1km_final"]
        d = z["contrasts"]["post_abs"]
        rows.append(
            [
                NAMES[m],
                "History" if w == "none" else "IFS",
                z["events"],
                fmt(d["estimate"]),
                " to ".join(map(fmt, d["date_block_95"])),
            ]
        )
    if rows:
        body.extend(
            [
                r"\subsection*{Reported injury collisions}The table compares absolute forecast error in the four complete half-hours following an isolated collision within 1 km with calendar-matched control windows. The unit is percentage points of mean site import. Reports on the target day were unavailable at issue. Intervals resample 28-day blocks.",
                table(
                    [
                        "Model",
                        "Inputs",
                        "Matched collisions",
                        "Difference (pp)",
                        "Paired 95% interval",
                    ],
                    rows,
                ),
            ]
        )
    body.append(r"""\newpage\section*{Does an activity measure improve the forecast?}
\includegraphics[width=\linewidth]{activity_models.pdf}
Each marker is the change in normalized absolute daily import error; lower values indicate better predictions. Bars show paired 95\% intervals. The visitor-origin experiment uses 1,362 hospital-days across three Exeter sites. The road-flow experiment uses 13,863 site-days at 53 sites. Gaps indicate a run awaiting scoring.

The weighting control changes the interpretation of the Exeter result. For Timestral, adding weather from the wider catchment improved daily import error by 0.29 points. Equal weighting of the same origins delivered 0.28 points. For T0-gamma, visit weights improved on equal weights by 0.13 points, but adding the visit-weighted deviations to the equal-weighted model changed error by only $-0.01$ points (95\% interval $-0.17$ to $+0.14$). Neither model improved simulated battery capture with consistent evidence. These results support reporting the weather geography, weighting control and end use together.""")
    record_rows = []
    for m in ("timestral", "t0gamma"):
        for w in ("none", "ifs"):
            p = OUT / f"periods_{m}_{w}.csv"
            if p.exists():
                z = pd.read_csv(p)
                z = z.loc[(z.model.eq(m + "_" + w)) & z.window.eq("whole record")].iloc[0]
                record_rows.append(
                    [
                        NAMES[m],
                        "History" if w == "none" else "IFS",
                        int(z.site_days),
                        fmt(z.nmae_pct),
                        fmt(z.captured_point_pct),
                    ]
                )
    if record_rows:
        body.extend(
            [
                r"\subsection*{Across the full electricity record}Each run covers 1,207 target dates from 18 January 2023 through 8 May 2026. The original coverage rule yields the eligible site-days below. Peak capture uses the original site battery and daily reset. These populations and battery sizes differ from the held-out trust experiment.",
                table(
                    [
                        "Model",
                        "Inputs",
                        "Eligible site-days",
                        "Site error (%)",
                        "Attainable cut captured (%)",
                    ],
                    record_rows,
                ),
            ]
        )
    body.extend(
        [
            r"""\small\textbf{Sources and reproducibility.} \href{https://github.com/mistralai/timestral}{Mistral Timestral-209M} and \href{https://huggingface.co/theforecastingcompany/t0-gamma}{The Forecasting Company T0-gamma}. Both used each package's published inference defaults, pinned revisions and bfloat16 CUDA autocasting. Timestral used its default symmetry averaging and non-negative clipping. T0-gamma used its unaugmented default. The local scripts save the forecasts, scoring units, paired comparisons and diagnostic tables. Traffic sources are \href{https://roadtraffic.dft.gov.uk/downloads}{DfT road traffic}, \href{https://www.gov.uk/government/statistical-data-sets/road-safety-open-data}{DfT road safety} and \href{https://webtris.highwaysengland.co.uk/}{National Highways WebTRIS}. Contains ECMWF open data."""
        ]
    )
    from sense_energy.data.mobility import ATTRIBUTION

    body.append(str(ATTRIBUTION).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_"))
    body.append(r"\end{document}")
    export_dir = study_report_dir("foundation_comparison")
    with TemporaryDirectory(dir=export_dir) as tmp:
        tmp = Path(tmp)
        (tmp / "transfer_models.pdf").symlink_to(OUT / "transfer_models.pdf")
        plot_activity(tmp)
        tex = tmp / "foundation_comparison.tex"
        tex.write_text("\n\n".join(body))
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
            cwd=tmp,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for name in ("activity_models.pdf", "activity_models.png"):
            (tmp / name).replace(OUT / name)
        (tmp / "foundation_comparison.pdf").replace(export_dir / "foundation_comparison.pdf")


if __name__ == "__main__":
    run()
