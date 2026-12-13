"""Generate the spatial and probabilistic forecasting supplement and its data workbook."""

from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import OUT
from matplotlib.backends.backend_pdf import PdfPages
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from pypdf import PdfWriter
from surveillance import ARCHIVE

from sense_energy.config import study_report_dir

NAMES = {
    "chronos2_load": "Chronos-2 · load",
    "t0gamma_load": "T0-gamma · load",
    "timestral_load": "Timestral · load",
    "ema": "Seasonal EMA",
    "sarima": "Seasonal ARIMA",
    "lgb_weather": "LightGBM · weather",
    "lgb_quantile": "Quantile LightGBM",
    "weekly_analog": "Twelve weekly analogues",
    "bayes_spatial": "Bayesian · spatial",
    "bayes_temporal": "Bayesian · temporal",
    "gnn_self": "Neural graph · self",
    "gnn_geo": "Neural graph · geography",
    "gnn_correlation": "Neural graph · correlation",
    "diffusion_geo": "Graph features · geography",
    "tiny_weather": "Small TimeXer · weather",
}
INK = "#193749"
TEAL = "#14877b"
BLUE = "#326596"
RED = "#b85c35"
PURPLE = "#73548c"
GREY = "#586670"
COLORS = [BLUE, TEAL, RED, PURPLE, "#9d850f", "#697378"]
ROOTS = {
    "Kraemer et al. (2025) · AI and epidemic modelling": "https://doi.org/10.1038/s41586-024-08564-w",
    "Flaxman et al. (2015) · spatial Gaussian processes": "https://proceedings.mlr.press/v37/flaxman15.html",
    "Unwin et al. (2020) · regional partial pooling": "https://www.nature.com/articles/s41467-020-19652-6",
    "Yu et al. (2018) · spatiotemporal graph convolutions": "https://www.ijcai.org/proceedings/2018/505",
    "Wu et al. (2019) · Graph WaveNet": "https://www.ijcai.org/proceedings/2019/264",
    "UKHSA · dated national surveillance releases": "https://www.gov.uk/government/collections/weekly-national-flu-reports",
}


def read(study, name):
    return pd.read_csv(OUT / study / (name + ".csv"))


def page(title, section):
    fig = plt.figure(figsize=(9, 10), facecolor="white")
    fig.text(0.075, 0.96, section, fontsize=10, color=TEAL, fontweight="bold")
    fig.text(0.075, 0.91, title, fontsize=22, color=INK, fontweight="bold")
    return fig


def paragraph(fig, y, message, width=102, size=11):
    fig.text(0.075, y, fill(message, width), va="top", linespacing=1.42, color=INK, fontsize=size)


def end(pdf, fig, n):
    fig.text(
        0.075,
        0.031,
        "NHS clinical-site electricity import  /  Forecasting study",
        color=GREY,
        fontsize=9,
    )
    fig.text(0.915, 0.031, str(n), color=GREY, fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def table(fig, box, columns, rows, widths):
    ax = fig.add_axes(box)
    ax.axis("off")
    t = ax.table(
        cellText=rows,
        colLabels=columns,
        loc="center",
        colWidths=widths,
        cellLoc="right",
        colLoc="right",
        bbox=[0, 0, 1, 1],
    )
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if r == 0 else ("#eaf3f3" if r % 2 else "#f5f8fa"))
        cell.get_text().set_color("white" if r == 0 else INK)
        if c == 0:
            cell.get_text().set_ha("left")


def document():
    export_dir = study_report_dir("hospital_forecast")
    residual = read("main", "residuals").set_index(["group", "model"])
    prob = read("main", "probability")
    native = prob[
        (prob["sample"] == "full") & (prob.distribution == "native") & (prob.group == "scheduled")
    ].set_index("model")
    pairs = read("main", "extended_pairs")
    concentration = read("main", "concentration")
    groups = [
        "scheduled",
        "bank holiday (event sample)",
        "heatwave (event sample)",
        "cold spell (event sample)",
        "doctor strike (event sample)",
        "high site import",
    ]
    labels = [
        "Regular schedule",
        "Bank holidays",
        "Heatwaves",
        "Cold spells",
        "Doctor strikes",
        "High site import",
    ]
    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
        }
    )
    with PdfPages(export_dir / "spatial_forecast_supplement.pdf") as pdf:
        fig = page(
            "How predictable is hospital electricity import?",
            "Forecast errors, uncertainty and spatial information",
        )
        paragraph(
            fig,
            0.855,
            "Day-ahead forecasts cover each local half-hour at 77 English clinical sites in 18 trusts. The main schedule contains 243,141 original meter readings on 69 dates from June 2025 to May 2026. A separate 31-site cohort covers 61 consecutive dates in November and December 2024.",
        )
        fig.text(
            0.075,
            0.735,
            "Forecast distributions on the main schedule",
            fontsize=14,
            color=INK,
            fontweight="bold",
        )
        show = [
            "weekly_analog",
            "bayes_temporal",
            "bayes_spatial",
            "gnn_self",
            "gnn_geo",
            "lgb_quantile",
            "chronos2_load",
            "t0gamma_load",
            "timestral_load",
        ]
        rows = []
        for m in show:
            r = native.loc[m]
            rows.append(
                [
                    NAMES[m],
                    f"{r.crps:.2f}",
                    f"{r.site_ncrps:.2f}",
                    f"{r.coverage80:.1f}",
                    f"{r.width80:.1f}",
                ]
            )
        table(
            fig,
            [0.075, 0.405, 0.85, 0.30],
            ["Model", "CRPS (kWh)", "Site CRPS (%)", "80% cover (%)", "Width (kWh)"],
            rows,
            [0.33, 0.16, 0.18, 0.18, 0.15],
        )
        paragraph(
            fig,
            0.37,
            "CRPS scores the whole predictive distribution. The kWh column averages across half-hours. Site CRPS divides each hospital’s total CRPS by its metered import, then weights hospitals equally. Interval coverage counts the share of readings inside each central interval. Width measures the uncertainty offered to an operator.",
            100,
            10,
        )
        c = native.loc["chronos2_load"]
        g = native.loc["t0gamma_load"]
        paragraph(
            fig,
            0.24,
            f"Chronos-2 gives mean CRPS of {c.crps:.2f} kWh. Its central 80% interval contains {c.coverage80:.1f}% of readings. T0-gamma covers {g.coverage80:.1f}% with a mean width of {g.width80:.1f} kWh. Quantile LightGBM provides a locally trained comparator on the same readings.",
            99,
        )
        paragraph(
            fig,
            0.115,
            "All sites contributed training-period history. The primary estimand is a future day at an established, well-metered site. These data represent a selected panel of English sites.",
            100,
            10,
        )
        end(pdf, fig, 1)

        fig = page("When forecasts miss", "Signed residuals and concentration")
        ax = fig.add_axes([0.25, 0.515, 0.68, 0.30])
        for i, m in enumerate(["chronos2_load", "lgb_weather", "ema"]):
            sub = residual.xs(m, level="model").loc[groups]
            yy = np.arange(len(groups)) + (i - 1) * 0.19
            ax.hlines(yy, sub.p05_pct, sub.p95_pct, color=COLORS[i], alpha=0.65)
            ax.scatter(sub.p50_pct, yy, s=26, label=NAMES[m], color=COLORS[i])
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(0, color=GREY, lw=0.8, ls="--")
        ax.set_xlabel("Forecast minus reading, % of site training mean")
        ax.legend(
            ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.50, 1.015), frameon=False
        )
        paragraph(
            fig,
            0.448,
            "Each line spans the 5th to 95th percentiles. Dots mark medians. Negative values indicate underprediction. Holiday, strike and weather-event rows use all sampled event dates. High import is the upper decile of each hospital’s training readings.",
            101,
            10,
        )
        cc = concentration.query("model=='chronos2_load' and top_fraction==0.05").set_index("unit")
        rr = residual.loc[("scheduled", "chronos2_load")]
        paragraph(
            fig,
            0.327,
            f"For Chronos-2 the middle 90% of signed errors spans {rr.p05_pct:.1f}% to {rr.p95_pct:.1f}% of a site’s training mean. In absolute kWh the largest 5% of half-hour errors account for {cc.loc['half-hours', 'absolute_kwh_share_pct']:.1f}% of total loss. The {int(cc.loc['sites', 'count'])} sites with the largest losses account for {cc.loc['sites', 'absolute_kwh_share_pct']:.1f}%. Large hospitals carry more weight in these kWh totals.",
        )
        lead = ["7–<12h", "12–<18h", "18–<24h", "24–<30h", "30h+"]
        r = residual.xs("chronos2_load", level="model").loc[lead]
        table(
            fig,
            [0.075, 0.09, 0.85, 0.13],
            ["Lead time", "Readings (%)", "Abs. kWh loss (%)", "Underprediction (%)"],
            [
                [s, f"{v.exposure_pct:.1f}", f"{v.abs_loss_share_pct:.1f}", f"{v.under_pct:.1f}"]
                for s, v in r.iterrows()
            ],
            [0.26, 0.24, 0.25, 0.25],
        )
        end(pdf, fig, 2)

        fig = page("How much uncertainty reaches the operator?", "Marginal calibration")
        ax = fig.add_axes([0.13, 0.53, 0.42, 0.29])
        z = read("main", "quantile_calibration")
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
        for i, m in enumerate(["chronos2_load", "t0gamma_load", "lgb_quantile", "weekly_analog"]):
            s = z[(z.model == m) & (z.distribution == "native") & (z["sample"] == "full")]
            ax.plot(s.nominal, s.observed, color=COLORS[i], marker=".", label=NAMES[m])
        ax.set(
            xlabel="Forecast quantile",
            ylabel="Fraction of readings below quantile",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax.set_aspect("equal")
        ax.legend(loc="upper left", bbox_to_anchor=(1.03, 0.82), frameon=False, fontsize=10)
        paragraph(
            fig,
            0.474,
            "The dotted diagonal gives the target frequency. The workbook includes 50%, 80% and 90% interval coverage, both tails and mean interval widths, plus each hospital’s scheduled 80% and 90% coverage.",
            100,
            10,
        )
        rows = []
        for name in ["chronos2_load", "t0gamma_load", "lgb_quantile", "weekly_analog"]:
            keep = prob[
                (prob.model == name) & (prob.distribution == "native") & (prob["sample"] == "full")
            ].set_index("group")
            rows.append([NAMES[name]] + [f"{keep.loc[g, 'coverage80']:.1f}" for g in groups[:4]])
        table(
            fig,
            [0.075, 0.215, 0.85, 0.17],
            ["80% interval", "Schedule", "Bank holidays", "Heatwaves", "Cold spells"],
            rows,
            [0.29, 0.17, 0.19, 0.17, 0.18],
        )
        paragraph(
            fig,
            0.17,
            "For point methods, including EMA and SARIMA, we also froze empirical error quantiles using the first 12 scheduled dates. The workbook compares all methods on subsequent issues. Lead time and time of day are coupled because every forecast was issued at 16:30 local.",
            100,
            10,
        )
        end(pdf, fig, 3)

        fig = page(
            "Do other hospitals improve the forecast?", "Spatial partial pooling and graph models"
        )
        comps = [
            ("bayes_spatial", "bayes_temporal", "Spatial Bayesian prior"),
            ("gnn_geo", "gnn_self", "Neural graph · geography"),
            ("gnn_correlation", "gnn_self", "Neural graph · load correlation"),
            ("gnn_shuffled", "gnn_self", "Neural graph · shuffled"),
            ("diffusion_geo", "diffusion_self", "Boosted trees · geography"),
            ("diffusion_correlation", "diffusion_self", "Boosted trees · load correlation"),
            ("diffusion_shuffled", "diffusion_self", "Boosted trees · shuffled"),
        ]
        ax = fig.add_axes([0.38, 0.50, 0.53, 0.34])
        for i, (study, offset) in enumerate([("main", -0.12), ("mobility", 0.12)]):
            p = read(study, "extended_pairs")
            p = p[(p.group == "scheduled") & (p.measure == "absolute error")].set_index(
                ["model", "reference"]
            )
            for n, (m, ref, _) in enumerate(comps):
                v = p.loc[(m, ref)]
                ax.hlines(n + offset, v.lo, v.hi, color=COLORS[i])
                ax.scatter(
                    v.change_pp,
                    n + offset,
                    s=23,
                    color=COLORS[i],
                    label=["Main", "Mobility"][i] if n == 0 else None,
                )
        ax.axvline(0, ls="--", lw=0.8, color=GREY)
        ax.set_yticks(range(len(comps)), [v[2] for v in comps])
        ax.invert_yaxis()
        ax.set_xlabel("Change in equal-site normalized MAE (percentage points)")
        ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=9)
        paragraph(
            fig,
            0.436,
            "Negative changes favour the spatial model. Bars resample 14-day calendar blocks jointly across hospitals. Each spatial model has a matched temporal control. A relabelled network preserves graph degrees and provides a placebo. The short mobility cohort contributes just five blocks.",
            100,
            10,
        )
        p = pairs[(pairs.group == "scheduled") & (pairs.measure == "absolute error")].set_index(
            ["model", "reference"]
        )
        a = p.loc[("gnn_correlation", "gnn_self")]
        b = p.loc[("gnn_correlation", "gnn_shuffled")]
        mob_graph = (
            read("mobility", "extended_pairs")
            .query(
                "group=='scheduled' and measure=='absolute error' and model=='gnn_correlation' and reference=='gnn_self'"
            )
            .iloc[0]
        )
        paragraph(
            fig,
            0.313,
            f"Connecting hospitals with similar historical load changes improved the neural model by {-a.change_pp:.2f} points versus self-only (95% interval {-a.hi:.2f} to {-a.lo:.2f}). Its advantage over shuffled neighbours was only {-b.change_pp:.2f} points. In the shorter mobility cohort, correlation neighbours increased error by {mob_graph.change_pp:.2f} points. Geography and Bayesian spatial pooling yielded little change in the main cohort.",
        )
        dep = read("main", "spatial_residuals").query("model=='chronos2_load'").set_index("range")
        paragraph(
            fig,
            0.172,
            f"Simultaneous Chronos-2 errors had median site-pair correlation {dep.loc['<25 km', 'median_simultaneous_error_correlation']:.2f} within 25 km and {dep.loc['100+ km', 'median_simultaneous_error_correlation']:.2f} beyond 100 km. A neighbour’s error at the target half-hour becomes observable only after that forecast has been issued.",
            100,
            10,
        )
        end(pdf, fig, 4)

        fig = page(
            "Does respiratory surveillance add signal?",
            "Released national and regional observations",
        )
        ax = fig.add_axes([0.13, 0.55, 0.77, 0.26])
        v = pd.read_parquet(ARCHIVE / "vintages.parquet")
        for i, area in enumerate(
            [
                "England",
                "London",
                "Midlands and East of England",
                "North of England",
                "South of England",
            ]
        ):
            sub = v[
                (v.region == area) & (v.virus == "flu") & (v.release >= pd.Timestamp("2024-06-01"))
            ].sort_values("available")
            ax.scatter(sub.available, sub.positivity, s=8, color=COLORS[i], label=area)
        ax.set_ylabel("DataMart influenza positivity (%)")
        ax.tick_params(axis="x", rotation=22, labelsize=9)
        ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.04, 1.00))
        paragraph(
            fig,
            0.46,
            f"We recovered {v.release.nunique()} dated UKHSA releases with usable indicators. A forecast may use a release from the next local midnight, with a 27-day maximum age from the surveillance week’s Monday. Predictors cover influenza, RSV and SARS-CoV-2. Positive-test percentages describe sentinel testing across a region. Their relation to activity at any one hospital is indirect.",
            101,
            10,
        )
        comps = [
            ("resp_national", "resp_calendar_weather", "National vs calendar/weather"),
            ("resp_regional", "resp_national", "Regional + national vs national"),
            ("resp_regional", "resp_availability", "Levels vs release-availability control"),
            ("resp_wave", "resp_regional", "Add weekly change to virus levels"),
        ]
        rows = []
        for m, ref, label in comps:
            values = []
            for study in ["main", "mobility"]:
                p = (
                    read(study, "extended_pairs")
                    .query("group=='scheduled' and measure=='absolute error'")
                    .set_index(["model", "reference"])
                    .loc[(m, ref)]
                )
                values.append(f"{p.change_pp:+.2f} [{p.lo:+.2f}, {p.hi:+.2f}]")
            rows.append([label, *values])
        table(
            fig,
            [0.075, 0.207, 0.85, 0.13],
            ["Change in site error (points)", "Main cohort", "Mobility cohort"],
            rows,
            [0.48, 0.26, 0.26],
        )
        paragraph(
            fig,
            0.16,
            "All arms include the same demand history, issued temperature, calendar, annual cycle and geography. The national and regional arms also receive indicator-availability flags. The availability-only arm measures what those flags contribute. Weekly change measures the slope between two previously released observations up to three weeks apart. Testing and reporting practices may shift.",
            100,
            10,
        )
        end(pdf, fig, 5)

        fig = page(
            "What changes at hospital and trust level?",
            "Matched calibration dates and site heterogeneity",
        )
        paragraph(
            fig,
            0.86,
            "A common calibration exercise gives each point model an uncertainty interval. Residual quantiles were fitted on the first 12 scheduled dates and then held fixed. The following comparison uses the remaining 57 scheduled main-cohort dates.",
            102,
        )
        selection = prob[
            (prob["sample"] == "after calibration") & (prob.group == "scheduled")
        ].set_index(["distribution", "model"])
        rows = []
        for m in [
            "ema",
            "sarima",
            "lgb_weather",
            "gnn_correlation",
            "chronos2_load",
            "t0gamma_load",
        ]:
            v = selection.loc[("frozen residuals", m)]
            rows.append(
                [
                    NAMES[m],
                    f"{v.crps:.2f}",
                    f"{v.site_ncrps:.2f}",
                    f"{v.coverage80:.1f}",
                    f"{v.width80:.1f}",
                ]
            )
        table(
            fig,
            [0.075, 0.56, 0.85, 0.19],
            [
                "Frozen residual intervals",
                "CRPS (kWh)",
                "Site CRPS (%)",
                "80% cover (%)",
                "Width (kWh)",
            ],
            rows,
            [0.33, 0.16, 0.18, 0.18, 0.15],
        )
        h = read("main", "hierarchy_errors")
        sites = h[(h.level == "site") & (h.model == "chronos2_load")].nmae
        coverage = read("main", "site_probability")
        sites80 = coverage[
            (coverage.model == "chronos2_load")
            & (coverage.distribution == "native")
            & (coverage["sample"] == "full")
        ].coverage80
        agg = read("main", "aggregate_probability")
        trusts = agg[(agg.model == "chronos2_load") & (agg.level == "trust")]
        paragraph(
            fig,
            0.51,
            f"Across individual hospitals, Chronos-2’s median normalized MAE was {sites.median():.1f}%. Its middle half of site errors ranged from {sites.quantile(0.25):.1f}% to {sites.quantile(0.75):.1f}%. Site-level coverage of its native 80% interval ranged from {sites80.min():.1f}% to {sites80.max():.1f}%. A pooled coverage figure hides that variation.",
        )
        paragraph(
            fig,
            0.35,
            f"For trust totals we added the participating hospitals’ forecasts at each half-hour and calibrated on simultaneous aggregate errors. {len(trusts)} of 18 trusts had sufficient complete-roster readings. Their median 80% coverage with bottom-up Chronos forecasts was {trusts.coverage80.median():.1f}%. No half-hour in the calibration window had original readings and forecasts for all 77 sites, so a fixed-panel interval score is unavailable.",
        )
        mobile_r = (
            read("mobility", "residuals")
            .query("model=='chronos2_load' and group=='high footfall'")
            .iloc[0]
        )
        paragraph(
            fig,
            0.19,
            f"High-footfall conditions accounted for {mobile_r.exposure_pct:.1f}% of readings and {mobile_r.abs_loss_share_pct:.1f}% of Chronos absolute kWh loss in the 31-site mobility cohort. High footfall means visits exceeded that site’s training-period 90th percentile. The workbook gives parallel comparisons for equipment, weather, strikes, energy prices and four training-derived load-shape clusters.",
            100,
            10,
        )
        end(pdf, fig, 6)

        fig = page("Design, interpretation and sources", "Reproducibility")
        paragraphs = [
            (
                0.862,
                "Forecast targets and sampling",
                "Original half-hour electricity import in kWh. Event-enriched dates supply conditional error distributions. Scheduled dates supply prevalence and concentration. Actual weather, wholesale prices, national demand, strike dates, site-load extremes and same-day footfall label strata after the forecast. Equipment groups use estate returns. Wind, rain, solar, price, load and high footfall cutoffs come from training data.",
            ),
            (
                0.708,
                "Graph construction and Bayesian regression",
                "Four peer hospitals per site were selected by great-circle distance or training-period correlation of weekly load differences. Eligible donors need meter history before the issue. The 7,103-parameter graph network convolves two weeks of 6-hour summaries, aggregates peer embeddings and predicts seven quantiles. The boosted-tree graph uses four peer summary features. Bayesian site coefficients share an empirical mean and either independent deviations or a Matérn-3/2 distance prior. Validation selects range and prior scale.",
            ),
            (
                0.526,
                "Predictive distributions and dependence",
                "The common grid has 13 quantiles from 0.05 to 0.95. We integrate CRPS exactly under linear interpolation with constant end tails. Tail extrapolation would change the score. Predicted import is bounded below by zero. The Gaussian Bayesian grid includes site noise and coefficient uncertainty conditional on fitted hyperparameters. Frozen residual intervals use site and lead groups with a pooled fallback under 24 calibration readings.",
            ),
            (
                0.367,
                "Scope of the hospital panel",
                "The hierarchical workbook sums coincident forecasts over the observed hospitals in each trust, training load-shape cluster and the panel. Its reporting-site counts give the denominator at each level. The panel total represents the participating sites. Trust and panel interval scores use simultaneous aggregate errors from the first 12 scheduled dates and evaluate complete-roster half-hours thereafter. The neural graph comparison uses one random seed. Error intervals condition on fitted models. Independent prospective seasons would test reproducibility.",
            ),
        ]
        for y, title, body in paragraphs:
            fig.text(0.075, y, title, fontsize=12, color=INK, fontweight="bold")
            paragraph(fig, y - 0.02, body, 111, 9.5)
        for i, (title, url) in enumerate(ROOTS.items()):
            fig.text(
                0.075 + (i % 2) * 0.44,
                0.184 - (i // 2) * 0.037,
                title,
                fontsize=8.5,
                color=BLUE,
                url=url,
            )
        fig.text(
            0.075,
            0.065,
            "Companion workbook contains both cohorts, source URLs and all model arms.",
            fontsize=9,
            color=GREY,
        )
        end(pdf, fig, 7)


def workbook():
    export_dir = study_report_dir("hospital_forecast")
    with pd.ExcelWriter(export_dir / "spatial_forecast_results.xlsx", engine="openpyxl") as writer:
        contents = pd.DataFrame(
            [
                (
                    "Residuals",
                    "Signed errors are forecast minus actual. Percentile columns are percentages of each site’s fixed training mean. Exposure and pooled kWh loss shares use scheduled dates.",
                ),
                (
                    "Probability",
                    "CRPS and widths are kWh. Site nCRPS is an equal-site percentage. Coverage, below and above are percentages. Full and after-calibration dates are labelled.",
                ),
                (
                    "Pairwise",
                    "Model minus reference. A negative change in site-normalized absolute error or CRPS favours the named model. Wins are strict half-hour wins. Limits use 499 date-block bootstrap draws. Fewer than four blocks have no interval.",
                ),
                (
                    "Hierarchy",
                    "Site, four training load-shape clusters, trust and observed participating panel. Coincident sums use original available targets in both actuals and forecasts. Site counts vary by half-hour.",
                ),
                (
                    "Coverage",
                    "Site coverage is marginal. Fixed-roster aggregate intervals use the empirical distribution of coincident aggregate errors on calibration dates. Sparse aggregates are flagged.",
                ),
                (
                    "Sources",
                    "UKHSA archive tab contains publication dates, use dates, file hashes and exact source URLs. Cells show counts and percentages from official releases.",
                ),
            ],
            columns=["Results", "Interpretation"],
        )
        contents.to_excel(writer, sheet_name="Read me", index=False)
        sheets = {
            "residuals": "Residuals",
            "probability": "Probability",
            "quantile_calibration": "Calibration",
            "site_probability": "Site coverage",
            "aggregate_probability": "Aggregate coverage",
            "concentration": "Concentration",
            "extended_pairs": "Paired",
            "hierarchy_errors": "Hierarchy",
            "spatial_residuals": "Spatial correlation",
            "load_cluster_profiles": "Cluster profiles",
            "gnn_validation": "Neural validation",
            "graph_validation": "Graph validation",
            "resp_validation": "Surveillance fit",
            "wave_validation": "Wave fit",
            "bayesian_validation": "Bayesian fit",
        }
        for st, prefix in [("main", "Main"), ("mobility", "Mob")]:
            for fname, label in sheets.items():
                read(st, fname).to_excel(writer, sheet_name=f"{prefix} {label}", index=False)
            k = pd.read_parquet(OUT / st / "surveillance_issues.parquet")
            cols = [c for c in k if c.startswith(("national_", "regional_"))]
            k.groupby("split")[cols].agg(lambda s: 100 * s.notna().mean()).to_excel(
                writer, sheet_name=f"{prefix} release coverage"
            )
        pd.read_csv(ARCHIVE / "manifest.csv").to_excel(
            writer, sheet_name="UKHSA archive", index=False
        )
        pd.read_parquet(ARCHIVE / "vintages.parquet").to_excel(
            writer, sheet_name="UKHSA observations", index=False
        )
        for name, sheet in writer.sheets.items():
            sheet.freeze_panes = "C2" if "Paired" in name else "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for col in range(1, sheet.max_column + 1):
                sheet.column_dimensions[get_column_letter(col)].width = 30 if col <= 4 else 20
            for cell in sheet[1]:
                cell.font = Font(color="FFFFFF", bold=True)
                cell.fill = PatternFill("solid", fgColor="193749")
            if name == "Read me":
                sheet.column_dimensions["B"].width = 108
                for cell in sheet["B"][1:]:
                    cell.alignment = Alignment(wrap_text=True, vertical="center")
                    sheet.row_dimensions[cell.row].height = 34


if __name__ == "__main__":
    export_dir = study_report_dir("hospital_forecast")
    document()
    workbook()
    with PdfWriter() as writer:
        writer.append(
            export_dir / "hospital_forecasting.pdf", outline_item="Hospital forecasting benchmark"
        )
        writer.append(
            export_dir / "spatial_forecast_supplement.pdf",
            outline_item="Forecast distributions, spatial models and surveillance",
        )
        writer.write(export_dir / "hospital_forecasting_extended.pdf")
