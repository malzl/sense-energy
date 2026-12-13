"""Rebuild the integrated hospital forecast feature engineering and calibration report."""

import os
from textwrap import fill

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from design import OUT
from extended_report import BLUE, GREY, INK, PURPLE, RED, TEAL, page, paragraph, table
from extended_report import end as save_page
from horizon_design import LEADS
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from sense_energy.config import DATA_DIR, study_report_dir

COHORTS = {"main": "Main", "mobility": "Mobility-linked"}
SOURCES = {
    "Schefzik, Thorarinsdottir & Gneiting · Ensemble copula coupling (2013)": "https://doi.org/10.1214/13-STS443",
    "Gneiting et al. · Ensemble model output statistics (2005)": "https://doi.org/10.1175/MWR2904.1",
    "Clark et al. · The Schaake shuffle (2004)": "https://pubs.usgs.gov/publication/70027101",
    "Schefzik · A similarity-based implementation of the Schaake shuffle": "https://arxiv.org/abs/1507.02079",
    "Rasmussen & Williams · Gaussian process regression": "https://gaussianprocess.org/gpml/chapters/RW2.pdf",
    "UK Health Security Agency · English weekly surveillance publications": "https://www.gov.uk/government/statistics/national-flu-and-covid-19-surveillance-reports-2024-to-2025-season",
    "European Centre for Medium-Range Weather Forecasts · TIGGE ensemble archive": "https://ecds.ecmwf.int/datasets/tigge-forecasts?tab=overview",
}
REQUIRED = {
    "spatial_paired",
    "spatial_reconstruction",
    "wx_paired",
    "wx_scores",
    "wx_locations",
    "cal_site",
    "cal_site_paired",
    "cal_trust",
    "cal_trust_paired",
    "stack_scores",
    "stack_paired",
    "resp_scores",
    "resp_paired",
    "resp_projection_validation",
    "regimes",
    "regime_paired",
    "site_reliability",
}
COLORS = (INK, TEAL, BLUE, PURPLE, RED)
MARKERS = ("o", "s", "^", "D", "x")


def load_tables():
    data = {}
    for study in COHORTS:
        files = {f.stem: f for f in (OUT / study / "engineering").glob("*.csv")}
        expected = REQUIRED | {"ecc_trust", "ecc_paired", "wx_placement_paired"}
        if study == "mobility":
            expected |= {"vis_scores", "vis_target", "vis_paired"}
        if missing := expected.difference(files):
            raise FileNotFoundError(f"{study} requires {sorted(missing)}")
        for stem, file in files.items():
            f = pd.read_csv(file)
            data.setdefault(stem, []).append(f.assign(study=study))
    return {key: pd.concat(parts, ignore_index=True) for key, parts in data.items()}


def choose(d, **fields):
    for k, v in fields.items():
        d = d[d[k].eq(v)]
    return d


def one(d, **fields):
    rows = choose(d, **fields)
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} rows for {fields}")
    return rows.iloc[0]


def note(fig, y, wording):
    fig.text(0.075, y, fill(wording, 120), va="top", linespacing=1.38, fontsize=9.4, color=GREY)


def head(fig, y, wording):
    fig.text(0.075, y, wording, fontsize=13, color=INK, fontweight="bold")


def end(pdf, fig, number):
    # Keep page and left-aligned plot titles inside their printable column.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in fig.texts:
        bounds = label.get_window_extent(renderer)
        remaining = 0.94 * fig.bbox.width - bounds.x0
        if bounds.width > remaining > 0 and label.get_fontsize() >= 12:
            label.set_fontsize(label.get_fontsize() * remaining / bounds.width)
    for ax in fig.axes:
        label = ax._left_title
        if label.get_text():
            available = ax.get_window_extent(renderer).width
            width = label.get_window_extent(renderer).width
            if width > available:
                label.set_fontsize(label.get_fontsize() * available / width)
    save_page(pdf, fig, number)


def heading(title, section, description):
    fig = page(title, section)
    paragraph(fig, 0.856, description, width=105, size=10.6)
    return fig


def axes(fig, box, title):
    ax = fig.add_axes(box)
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold", pad=9, color=INK)
    ax.grid(axis="y", alpha=0.17)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5, length=3)
    return ax


def serial_legend(fig, arms, y, cols=None):
    handles = [
        Line2D([], [], color=COLORS[i], marker=MARKERS[i], ms=4, lw=1.6, label=label)
        for i, (_, label) in enumerate(arms)
    ]
    fig.legend(
        handles=handles,
        ncols=cols or len(arms),
        loc="center",
        bbox_to_anchor=(0.50, y),
        frameon=False,
        fontsize=8.6,
        handlelength=1.6,
        columnspacing=1.5,
    )


def curves(fig, d, metric, arms, title, y=0.53, h=0.20):
    for i, (study, name) in enumerate(COHORTS.items()):
        ax = axes(fig, [0.090 + 0.465 * i, y, 0.365, h], f"{name} · {title}")
        for k, (arm, _) in enumerate(arms):
            part = choose(d, study=study, model=arm).set_index("lead").loc[list(LEADS)]
            ax.plot(range(5), part[metric], color=COLORS[k], marker=MARKERS[k], ms=4, lw=1.8)
        ax.set_xticks(range(5), LEADS)
        ax.set_xlabel("Days before target", fontsize=9)
        if metric == "coverage80":
            ax.axhline(80, color=GREY, lw=0.8, ls="--")
    serial_legend(fig, arms, y - 0.068)


def ci(r, digits=2):
    if not np.isfinite(r.lo):
        return "insufficient blocks"
    return f"{r.lo:+.{digits}f} to {r.hi:+.{digits}f}"


def contrast(d, study, m, r, h, metric="site_ncrps", **kwargs):
    return one(d, study=study, model=m, reference=r, lead=h, metric=metric, **kwargs)


def overview(pdf, d):
    f = heading(
        "What improves a hospital electricity forecast?",
        "Half-hourly electricity import · English NHS sites",
        "The same site and target half-hour are forecast from 16:30 UK time at five leads. We test model combinations, local calibration and engineered inputs on 77 sites in the main cohort and 31 sites in the earlier mobility-linked cohort.",
    )
    arms = [
        ("chronos", "Chronos-2"),
        ("tree", "Calendar LightGBM"),
        ("fixed_season_pair", "50:50 seasonal pair"),
        ("learned_season_pair", "Learned seasonal pair"),
        ("transformed_inputs", "Combined engineered models"),
    ]
    curves(f, d["stack_scores"], "site_ncrps", arms, "normalized CRPS (%)", 0.555, 0.19)
    head(f, 0.445, "Does the more complex combination add predictive value?")
    rows = []
    for study, name in COHORTS.items():
        for h in (1, 7, 14):
            z = one(d["stack_scores"], study=study, lead=h, model="transformed_inputs")
            season = one(d["stack_scores"], study=study, lead=h, model="learned_season_pair")
            against = contrast(
                d["stack_paired"], study, "transformed_inputs", "learned_season_pair", h
            )
            relative = contrast(d["stack_paired"], study, "transformed_inputs", "raw_inputs", h)
            rows.append(
                [
                    name,
                    h,
                    f"{season.site_ncrps:.2f}",
                    f"{z.site_ncrps:.2f}",
                    f"{against.change:+.2f}",
                    ci(against),
                    f"{relative.change:+.2f}",
                ]
            )
    table(
        f,
        [0.075, 0.235, 0.85, 0.176],
        ["Cohort", "Days", "Pair¹ CRPS", "Full CRPS", "Full − pair", "95% interval", "Δ vs raw²"],
        rows,
        [0.18, 0.07, 0.14, 0.14, 0.14, 0.20, 0.13],
    )
    note(
        f,
        0.208,
        "¹ The two-model combination learns weights on Chronos and a LightGBM with seasonal harmonics, area and issued weather at D1/D2. ² The raw and full combinations both use Chronos, a calendar tree and EMOS. The full forecast substitutes a spatial correction and projected positivity for the own-site correction and current positivity.",
    )
    m = one(d["stack_scores"], study="main", lead=1, model="chronos")
    n = one(d["stack_scores"], study="mobility", lead=1, model="chronos")
    note(
        f,
        0.109,
        f"Main evaluation covers {int(m.rows):,} scheduled half-hours on {int(m.dates)} dates from June 2025 to May 2026. The earlier cohort covers {int(n.rows):,} half-hours on {int(n.dates)} dates in November–December 2024. Lower CRPS is better. A negative change favours the added inputs.",
    )
    end(pdf, f, 1)


def surveillance(pdf, d):
    f = heading(
        "From surveillance releases to forecasts",
        "Auxiliary time series · Respiratory test positivity",
        "Weekly UKHSA publications provide the information available at each issue. We model current positivity, earlier releases, seasonal departures and recent changes, then forecast positivity for the target week using a damped trend.",
    )
    arms = [
        ("resp_raw", "Current level vs control"),
        ("resp_transformed", "Transforms vs current"),
        ("resp_projected", "Projection vs transforms"),
    ]
    refs = ["resp_control", "resp_raw", "resp_transformed"]
    for i, (study, name) in enumerate(COHORTS.items()):
        ax = axes(f, [0.09 + 0.465 * i, 0.565, 0.365, 0.165], f"{name} · change in CRPS (pp)")
        for j, ((model, _), ref) in enumerate(zip(arms, refs, strict=True)):
            v = (
                choose(
                    d["resp_paired"], study=study, model=model, reference=ref, metric="site_ncrps"
                )
                .set_index("lead")
                .loc[list(LEADS)]
            )
            x = np.arange(len(LEADS)) + (j - 1) * 0.19
            ax.errorbar(
                x,
                v.change,
                yerr=[np.maximum(0, v.change - v.lo), np.maximum(0, v.hi - v.change)],
                c=COLORS[j],
                fmt=MARKERS[j],
                ms=3.5,
                lw=1.1,
                capsize=1.8,
            )
        ax.axhline(0, color=GREY, ls="--", lw=0.8)
        ax.set_xticks(range(5), LEADS)
        ax.set_xlabel("Days before target", fontsize=9)
    serial_legend(f, arms, 0.492)
    head(f, 0.451, "Do the transformations improve demand forecasts?")
    rows = []
    for study, name in COHORTS.items():
        for h in (1, 7, 14):
            a = contrast(d["resp_paired"], study, "resp_raw", "resp_control", h)
            b = contrast(d["resp_paired"], study, "resp_projected", "resp_raw", h)
            aux = choose(
                d["resp_projection_validation"],
                study=study,
                lead=h,
                location="national",
                virus="flu",
            )
            flu = (
                "—"
                if aux.empty
                else f"{aux.iloc[0].persistence_mae_pp:.2f} / {aux.iloc[0].projection_mae_pp:.2f}"
            )
            rows.append([name, h, f"{a.change:+.2f}", f"{b.change:+.2f}", ci(b), flu])
    table(
        f,
        [0.075, 0.243, 0.85, 0.17],
        ["Cohort", "Days", "Raw − control", "Full − raw", "95% interval", "Flu MAE¹"],
        rows,
        [0.20, 0.08, 0.19, 0.15, 0.21, 0.17],
    )
    note(
        f,
        0.213,
        "¹ National influenza positivity forecast errors are percentage points of reported positivity, with persistence first and the damped projection second. The three electricity columns are changes in normalized CRPS. Auxiliary verification uses the first released value for the target week.",
    )
    additions = []
    for arm in ("resp_annual_only", "resp_area_only", "resp_season_area"):
        z = contrast(d["resp_components_paired"], "main", arm, "lgb_q_calendar", 14)
        additions.append(f"{z.change:+.2f} [{z.lo:+.2f}, {z.hi:+.2f}]")
    note(
        f,
        0.126,
        f"An exploratory D14 main-cohort check isolates annual harmonics alone ({additions[0]} points), area alone ({additions[1]}) and both ({additions[2]}) versus the calendar tree. Respiratory contrasts hold these terms, release age and availability fixed.",
    )
    end(pdf, f, 2)


def spatial(pdf, d):
    f = heading(
        "Who supplies useful spatial information?",
        "Gaussian-process reconstruction and forecasting",
        "Each hospital’s recent load is compared with the same half-hours in four earlier weeks. A Matérn spatial model estimates the local departure using other sites’ meters. We feed its output to a second model correcting the Chronos median.",
    )
    recon = d["spatial_reconstruction"]
    names = [
        ("shuffled", "Shuffled map"),
        ("gp", "Distance"),
        ("gp_profile", "Distance + profile"),
        ("all_sites", "Estate mean"),
    ]
    for col, (s, label) in enumerate(COHORTS.items()):
        ax = axes(
            f, [0.195 + 0.455 * col, 0.555, 0.26, 0.19], f"{label} · observed 24-hour anomaly"
        )
        vals = [
            one(recon, study=s, lead=1, model=m, channel="24h").median_within_site_correlation
            for m, _ in names
        ]
        ax.barh(range(4), vals, color=[GREY, BLUE, PURPLE, TEAL], height=0.62)
        ax.set_yticks(range(4), [n for _, n in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(0.53, 1.16 * max(vals)))
        ax.set_xlabel("Median within-site correlation", fontsize=9)
        for i, v in enumerate(vals):
            ax.text(v + 0.006, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
    head(f, 0.445, "Does a neighbour estimate improve future site demand?")
    rows = []
    for s, label in COHORTS.items():
        for h in (1, 7, 14):
            v = contrast(d["spatial_paired"], s, "gp_matched_shrink", "own", h)
            b = one(d["spatial_support"], study=s, lead=h, model="gp_matched_shrink")
            rows.append(
                [
                    label,
                    h,
                    int(b.neighbors),
                    int(b.range_km),
                    f"{b.mean_donor_distance_km:.0f}",
                    f"{v.change:+.3f}",
                    ci(v, 3),
                ]
            )
    table(
        f,
        [0.075, 0.242, 0.85, 0.172],
        ["Cohort", "Days", "Donors", "Range km", "Mean km", "Δ CRPS", "95% interval"],
        rows,
        [0.19, 0.07, 0.10, 0.13, 0.13, 0.15, 0.23],
    )
    note(
        f,
        0.212,
        "Charts use the latest completed 24 hours at day-one issue and withhold the focal meter from the reconstruction. The table scores future half-hours and compares spatial against own-site adjustment with identical shrinkage. Lower values favour the geographic field.",
    )
    note(
        f,
        0.121,
        "The learned profile kernel tracks the contemporaneous main-cohort departures more closely than distance alone. At future meter targets the main-cohort matched-shrinkage comparisons all span zero. Sensitivities include shuffled locations and a one-kilometre exclusion for co-located sites.",
    )
    end(pdf, f, 3)


def weather(pdf, d):
    f = heading(
        "Which weather forecast should represent a site?",
        "Day-ahead issued ensemble · Location and thermal response",
        "Ten perturbation members of the 00 UTC ECMWF forecast supply plausible temperature trajectories. We add their mean and spread, then degree-threshold exposures, six-hour change and a smoothed twelve-hour temperature.",
    )
    rows = []
    for s, label in COHORTS.items():
        for m, name, ref in [
            ("control", "Issued control", ""),
            ("members", "Nearest ensemble", "control"),
            ("transformed", "Thermal transforms", "members"),
            ("located", "Selected locations", "transformed"),
        ]:
            z = one(d["wx_scores"], study=s, lead=1, model=m)
            diff = contrast(d["wx_paired"], s, m, ref, 1) if ref else None
            rows.append(
                [
                    label,
                    name,
                    f"{z.site_ncrps:.3f}",
                    f"{z.coverage80:.1f}",
                    f"{diff.change:+.3f}" if ref else "—",
                    ci(diff, 3) if ref else "—",
                ]
            )
    table(
        f,
        [0.075, 0.591, 0.85, 0.167],
        ["Cohort", "Added information", "CRPS (%)", "Coverage (%)", "Δ vs prior", "95% interval"],
        rows,
        [0.18, 0.23, 0.14, 0.15, 0.12, 0.18],
    )
    head(f, 0.545, "How many archived locations did each site select?")
    geo = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code")
    outlines = gpd.read_file(DATA_DIR / "geo/nhs_regions_en.geojson").to_crs(epsg=27700)
    outlines.geometry = outlines.geometry.simplify(1700)
    handles = []
    for i, (study, name) in enumerate(COHORTS.items()):
        ax = f.add_axes([0.09 + 0.44 * i, 0.301, 0.39, 0.198])
        outlines.plot(ax=ax, color="#F1F4F4", edgecolor="#A4B5BB", linewidth=0.45)
        frame = (
            choose(d["wx_placement"], study=study)
            .set_index("site")
            .join(geo[["eastings", "northings"]])
        )
        for j, (count, color) in enumerate([(1, BLUE), (3, TEAL), (5, RED)]):
            part = frame[frame.selected_cells == count]
            ax.scatter(
                part.eastings,
                part.northings,
                c=color,
                marker=MARKERS[j],
                s=12,
                alpha=0.87,
                linewidths=0.2,
                edgecolors="white",
            )
            if i == 0:
                handles.append(
                    Line2D(
                        [],
                        [],
                        marker=MARKERS[j],
                        ls="",
                        ms=5,
                        color=color,
                        label=f"{count} location" + ("s" if count > 1 else ""),
                    )
                )
        ax.set_title(name, loc="center", fontsize=9, fontweight="bold", pad=1, color=INK)
        ax.axis("off")
    f.legend(
        handles=handles,
        ncols=3,
        loc="center",
        bbox_to_anchor=(0.50, 0.283),
        frameon=False,
        fontsize=8,
    )

    rows = []
    for s, n in COHORTS.items():
        part = choose(d["wx_placement"], study=s)
        counts = part.selected_cells.value_counts()
        errors = [
            np.average(part[c], weights=part.weather_halfhours)
            for c in ("mae_nearest_c", "mae_selected_c")
        ]
        rows.append(
            [n, *[int(counts.get(k, 0)) for k in (1, 3, 5)], *[f"{err:.3f}" for err in errors]]
        )
    table(
        f,
        [0.075, 0.179, 0.85, 0.079],
        ["Cohort", "1 cell", "3 cells", "5 cells", "Nearest MAE (°C)", "Selected MAE (°C)"],
        rows,
        [0.19, 0.10, 0.10, 0.10, 0.25, 0.26],
    )
    note(
        f,
        0.153,
        "Forecast paths are deduplicated and pooled with inverse-distance weights using hospital coordinates as grid proxies. Sites select a pool on earlier temperature verification before validation. The map shows participating sites against English NHS region boundaries.",
    )
    note(
        f,
        0.086,
        "Temperature errors pool verified half-hours on scheduled test dates. Pool selection reduces the station-based temperature error in both cohorts. The electricity CRPS intervals for this location step include zero.",
    )
    end(pdf, f, 4)


def calibration(pdf, d):
    f = heading(
        "What does observed meter history recalibrate?",
        "Marginal distributions · Chronos-2",
        "EMOS fits forecast location and spread against earlier ground truth. An empirical alternative rescales observed errors by the forecast spread, with partial pooling across site, clock band and day type. Its rolling version refreshes every 28 days.",
    )
    arms = [
        ("raw", "Issued Chronos"),
        ("emos", "EMOS"),
        ("residual", "Fixed residuals"),
        ("rolling_residual", "Rolling residuals"),
        ("selected", "Validation choice"),
    ]
    curves(f, d["cal_site"], "coverage80", arms, "80% coverage (%)", 0.555, 0.182)
    head(f, 0.445, "Paired changes after calibration")
    rows = []
    for s, n in COHORTS.items():
        for h in (1, 7, 14):
            z = one(d["cal_site"], study=s, lead=h, model="raw")
            e = contrast(d["cal_site_paired"], s, "emos", "raw", h)
            r = contrast(d["cal_site_paired"], s, "rolling_residual", "raw", h)
            sel = contrast(d["cal_site_paired"], s, "selected", "raw", h)
            rows.append(
                [
                    n,
                    h,
                    f"{z.site_ncrps:.2f}",
                    f"{e.change:+.2f}",
                    f"{r.change:+.2f}",
                    f"{sel.change:+.2f}",
                    ci(sel),
                ]
            )
    table(
        f,
        [0.075, 0.23, 0.85, 0.18],
        ["Cohort", "Days", "Raw CRPS", "EMOS Δ", "Rolling Δ", "Chosen Δ", "95% interval¹"],
        rows,
        [0.19, 0.07, 0.15, 0.13, 0.13, 0.13, 0.20],
    )
    note(
        f,
        0.208,
        "¹ Each change is in normalized CRPS percentage points against the same issued Chronos quantiles. The final interval is for the pretest validation choice, which may retain the raw distribution or blend it with an adjustment. A zero change can therefore be exact.",
    )
    raw = one(d["cal_site"], study="main", lead=1, model="raw")
    adjusted = one(d["cal_site"], study="main", lead=1, model="emos")
    delta = contrast(d["cal_site_paired"], "main", "selected", "raw", 14)
    note(
        f,
        0.108,
        f"At D1 main-cohort EMOS moves 80% pooled coverage from {raw.coverage80:.1f}% to {adjusted.coverage80:.1f}% and changes CRPS by {adjusted.site_ncrps - raw.site_ncrps:+.2f} points. At D14 the validation choice changes CRPS by {delta.change:+.2f} points. Widths and all nominal levels appear in the workbook.",
    )
    end(pdf, f, 5)


def trust(pdf, d):
    f = heading(
        "How should the sites peak together?",
        "Trust forecasts · Rank dependence",
        "For each trust we sum site import at each half-hour, then take the daily maximum. Reordering the same 64 marginal scenario levels changes joint trajectories and the distribution of this coincident peak.",
    )
    z = choose(d["cal_trust"], model="raw")
    for idx, (s, n) in enumerate(COHORTS.items()):
        ax = axes(f, [0.091 + 0.465 * idx, 0.56, 0.365, 0.18], f"{n} · peak CRPS (%)")
        for i, (m, _) in enumerate(
            [
                ("iid", "Independent"),
                ("empirical_time", "Independent sites"),
                ("empirical", "Residual ranks"),
                ("schaake", "Measured ranks"),
                ("analog", "Similar days"),
            ]
        ):
            v = choose(z, study=s, method=m).set_index("lead").loc[list(LEADS)]
            ax.plot(range(5), v.peak_ncrps, marker=MARKERS[i], ms=4, color=COLORS[i], lw=1.6)
        ax.set_xticks(range(5), LEADS)
        ax.set_xlabel("Days before target", fontsize=9)
    serial_legend(
        f,
        [
            ("iid", "Independent"),
            ("empirical_time", "Independent sites"),
            ("empirical", "Residual ranks"),
            ("schaake", "Measured ranks"),
            ("analog", "Similar days"),
        ],
        0.493,
    )
    head(f, 0.445, "Holding marginal forecasts and donor sampling constant")
    rows = []
    for s, n in COHORTS.items():
        for h in (1, 14):
            for m, ref, lab in [
                ("schaake", "schaake_residual_control", "Measured vs residual"),
                ("analog", "random_subset", "Similar vs random"),
            ]:
                r = one(
                    d["cal_trust_paired"],
                    study=s,
                    lead=h,
                    model="raw",
                    method=m,
                    reference_model="raw",
                    reference_method=ref,
                    metric="peak_ncrps",
                )
                score = one(z, study=s, lead=h, method=m)
                rows.append([n, h, lab, f"{r.change:+.2f}", ci(r), f"{score.peak_coverage80:.1f}"])
    table(
        f,
        [0.075, 0.19, 0.85, 0.215],
        ["Cohort", "Days", "Rank comparison", "Δ peak CRPS", "95% interval", "Coverage (%)"],
        rows,
        [0.18, 0.06, 0.27, 0.15, 0.20, 0.14],
    )
    note(
        f,
        0.165,
        "The Schaake shuffle uses earlier measured load paths. The similarity-based variant uses earlier residual ranks on dates with similar issued demand, spread, season and day type. Random subsets use the same donor count. Independent-site controls preserve the individual site paths.",
    )
    before = one(d["cal_trust"], study="main", lead=14, model="raw", method="empirical")
    after = one(d["cal_trust"], study="main", lead=14, model="emos", method="empirical")
    note(
        f,
        0.091,
        f"With joint residual ranks at D14, main peak coverage is {before.peak_coverage80:.1f}% for raw Chronos and {after.peak_coverage80:.1f}% after EMOS. Trust CRPS uses the sum of site training means as denominator. Scores weight trusts equally. Full results cross all five marginal forecasts with each template.",
    )
    end(pdf, f, 6)


def error_regimes(pdf, d):
    f = heading(
        "Where does calibration break down?",
        "Residual distribution · Site and event reliability",
        "Pooled coverage gives every observed half-hour a vote. Each dot and whisker below instead summarizes a distribution across hospitals. Well-calibrated overall coverage can coexist with undercoverage at individual sites.",
    )
    labels = [
        ("chronos", "Chronos"),
        ("emos", "EMOS"),
        ("selected", "Chosen calibration"),
        ("fixed_season_pair", "50:50 seasonal pair"),
    ]
    for col, (s, n) in enumerate(COHORTS.items()):
        ax = axes(f, [0.206 + 0.447 * col, 0.554, 0.245, 0.18], f"{n} · D14 coverage")
        for i, (m, _) in enumerate(labels):
            part = choose(d["site_reliability"], study=s, model=m, lead=14)
            lo, mid, hi = part.coverage80.quantile([0.1, 0.5, 0.9])
            ax.hlines(i, lo, hi, color=COLORS[i], lw=2.6)
            ax.plot(mid, i, marker="o", color=COLORS[i], ms=5)
        ax.axvline(80, color=GREY, ls="--", lw=1)
        ax.set_yticks(range(4), [n for _, n in labels], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("10th, median and 90th percentiles (%)", fontsize=8)
    head(f, 0.447, "Main-cohort demand at 14 days")
    rows = []
    for group in (
        "scheduled",
        "bank holidays",
        "heatwaves",
        "cold spells",
        "high import",
        "winter scheduled",
        "weekends scheduled",
    ):
        raw = one(d["regimes"], study="main", group=group, lead=14, model="chronos")
        endmodel = one(d["regimes"], study="main", group=group, lead=14, model="fixed_season_pair")
        paired = contrast(
            d["regime_paired"], "main", "fixed_season_pair", "chronos", 14, group=group
        )
        rows.append(
            [
                group.title(),
                int(raw.dates),
                f"{raw.site_bias:+.1f}",
                f"{endmodel.site_bias:+.1f}",
                f"{raw.coverage80:.1f}",
                f"{endmodel.coverage80:.1f}",
                f"{paired.change:+.2f}",
            ]
        )
    table(
        f,
        [0.075, 0.223, 0.85, 0.19],
        ["Condition", "Dates", "Bias raw", "Bias comb.", "Cov. raw", "Cov. comb.", "Δ vs raw¹"],
        rows,
        [0.22, 0.07, 0.14, 0.15, 0.13, 0.15, 0.14],
    )
    note(
        f,
        0.194,
        "Signed bias is forecast minus actual, expressed as a percentage of site demand and averaged across sites. Pooled coverage is for the central 80% interval. ¹ The displayed combination averages Chronos with the seasonal-area LightGBM 50:50. Its paired CRPS change is relative to the issued Chronos forecast.",
    )
    note(
        f,
        0.10,
        "High import exceeds a site’s training-period 90th percentile. Named event groups include extra event dates. Groups overlap. The workbook gives subgroup intervals and date-block counts; rare events provide few independent opportunities for validation.",
    )
    end(pdf, f, 7)


def visits(pdf, d):
    f = heading(
        "Can a forecast of footfall inform demand?",
        "Mobility-linked cohort · Visitation and traffic",
        "At each issue we reconstruct earlier venue counts, a weighted eight-week same-weekday profile, variability, recent weekly surprise and a damped next-target forecast. The traffic feature stays fixed in each comparison.",
    )
    rows = []
    for h in (1, 7, 14):
        for a, b, n in [
            ("engineered", "raw", "One day"),
            ("engineered_7d", "raw_7d", "Seven days"),
        ]:
            x = one(d["vis_scores"], study="mobility", lead=h, model=a)
            r = contrast(d["vis_paired"], "mobility", a, b, h)
            rows.append(
                [
                    h,
                    n,
                    f"{x.site_nmae:.2f}",
                    f"{x.site_ncrps:.2f}",
                    f"{x.coverage80:.1f}",
                    f"{r.change:+.2f}",
                    ci(r),
                ]
            )
    table(
        f,
        [0.075, 0.515, 0.85, 0.20],
        ["Days", "Count delay", "MAE (%)", "CRPS (%)", "Cov. (%)", "Δ CRPS", "95% interval"],
        rows,
        [0.065, 0.16, 0.135, 0.135, 0.13, 0.14, 0.235],
    )
    note(
        f,
        0.482,
        "2026 venue polygons were matched retrospectively to 2024 counts. The vendor delivery times are unknown; both release delays are simulated. The reference uses the same delay with the latest completed day, latest matching weekday and earlier road volumes. The conditioned comparison isolates the richer visitation features.",
    )
    head(f, 0.35, "Intermediate targets and decision times")
    timing = d["vis_target"]
    cols = [c for c in timing.columns if c not in {"study"}]
    criterion = next(c for c in cols if "nmae" in c.lower())
    method = next(c for c in ["model", "method", "feature"] if c in cols)
    delay = next(c for c in cols if "delay" in c)
    rows = []
    for lag, g in timing.groupby(delay):
        h14 = g[g.lead.eq(14)]
        for a, name in [
            ("weekday", "Earlier matching weekday"),
            ("forecast_visits", "Projected visits"),
        ]:
            match = h14[h14[method].eq(a)]
            if len(match):
                rows.append([lag, name, f"{match.iloc[0][criterion]:.2f}"])
    table(
        f,
        [0.075, 0.173, 0.85, 0.127],
        ["Assumed delay (days)", "D14 footfall forecast", "Normalized visit MAE (%)"],
        rows,
        [0.27, 0.41, 0.32],
    )
    note(
        f,
        0.139,
        "Visit error scores the observed site counts. Electricity error scores the hospital meter on the same release assumption. The sample covers November and December 2024; the main cohort has no equivalent full-year linked test.",
    )
    end(pdf, f, 8)


def protocol(pdf):
    f = heading(
        "What the comparisons establish",
        "Evaluation and references",
        "All electricity scores use original half-hour import observations. The same outcomes are held fixed across leads and competing methods. The main and mobility-linked cohorts represent different dates and site rosters.",
    )
    for y, h, body in [
        (
            0.741,
            "Distributional verification",
            "Thirteen forecast quantiles from 5% to 95% define a piecewise-linear quantile function with constant tails. Normalized site CRPS and MAE divide each site’s summed error by its summed measured import, then average the site ratios. Coverage is inclusive and pools observed slots.",
        ),
        (
            0.618,
            "Using ground truth in sequence",
            "Calibration and spatial models fit earlier hindcasts, with a gap before the earliest test issue. Rolling calibration refreshes every 28 days using closed prior outcomes. Combination weights can update from completed scheduled forecasts in the preceding 120 days. At least five previous target dates are required; earlier issues use equal weights on Chronos and LightGBM.",
        ),
        (
            0.472,
            "Uncertainty and scope",
            "Paired 95% intervals resample 14-calendar-day blocks jointly across hospitals. The evaluation spans 25 occupied blocks in the main cohort and five in the shorter mobility cohort. Exploratory contrasts share many targets. Input receipt timestamps for meters and venue counts are incomplete. Hospitals and trusts represent participating sites in England.",
        ),
    ]:
        head(f, y, h)
        note(f, y - 0.029, body)
    head(f, 0.343, "Sources and methods")
    for i, (title, url) in enumerate(SOURCES.items()):
        f.text(0.075, 0.302 - 0.036 * i, title, fontsize=9.6, color=BLUE, url=url)
    end(pdf, f, 10)


def workbook(d, path):
    book = Workbook(write_only=True)
    labels = {
        "stack_scores": "Forecast combination scores",
        "stack_paired": "Combination contrasts",
        "stack_weights": "Pre-issue weights",
        "cal_site": "Site calibration",
        "cal_site_paired": "Site calibration contrasts",
        "cal_trust": "Joint trust forecasts",
        "cal_trust_paired": "Joint trust contrasts",
        "cal_donors": "Trust donor support",
        "cal_validation": "Calibration selection",
        "cal_support": "Calibration cutoffs",
        "regimes": "Regime scores",
        "regime_paired": "Regime contrasts",
        "site_reliability": "Site reliability",
        "spatial_scores": "Spatial scores",
        "spatial_paired": "Spatial contrasts",
        "spatial_reconstruction": "Spatial reconstruction",
        "spatial_sites": "Spatial site scores",
        "spatial_support": "Spatial support",
        "spatial_validation": "Spatial validation",
        "resp_scores": "Surveillance scores",
        "resp_paired": "Surveillance contrasts",
        "resp_regimes": "Surveillance regimes",
        "resp_regime_paired": "Respiratory regime contrasts",
        "resp_feature_coverage": "Surveillance availability",
        "resp_by_site": "Surveillance site scores",
        "resp_projection_validation": "Positivity verification",
        "resp_projection_paired": "Positivity contrasts",
        "resp_projection_trace": "Positivity verification dates",
        "wx_scores": "Weather scores",
        "wx_paired": "Weather contrasts",
        "wx_locations": "Weather locations",
        "vis_scores": "Visit scores",
        "vis_paired": "Visit contrasts",
        "vis_target": "Footfall verification",
    }
    index = [
        (
            "Purpose",
            "Hospital electricity feature engineering and calibration. All scores are retrospective forecasts at a recorded issue time.",
        ),
        (
            "Measurement",
            "Site errors are normalized by observed import and then averaged equally across sites. Coverage columns are percentages. Trust peak and aggregate CRPS use the sum of training means as the normalization.",
        ),
        (
            "Paired change",
            "First method minus reference method. Lower CRPS is better. A positive coverage change is an increase in empirical coverage. Use interval width and target coverage to interpret this.",
        ),
        (
            "Scope",
            "Main cohort June 2025–May 2026. Mobility-linked cohort November–December 2024. The same target dates and sites can appear at different leads.",
        ),
        ("Detailed input tables", "code/reports/hospital_forecast/{main,mobility}/engineering/"),
        *[
            (labels.get(k, k), f"{k}.csv · {len(v):,} rows across available cohorts")
            for k, v in sorted(d.items())
        ],
        *list(SOURCES.items()),
    ]
    for title, frame in [
        ("Contents", pd.DataFrame(index, columns=["Sheet or source", "Description"])),
        *[(labels.get(k, k), v) for k, v in sorted(d.items())],
    ]:
        ws = book.create_sheet(title)
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(frame.columns))}{len(frame) + 1}"
        for i, c in enumerate(frame.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = max(
                13,
                len(c) + 2,
                {
                    "model": 27,
                    "reference": 26,
                    "reference_model": 26,
                    "method": 27,
                    "reference_method": 27,
                    "group": 48,
                    "metric": 26,
                    "feature": 33,
                    "site": 16,
                    "Description": 115,
                    "Sheet or source": 50,
                }.get(c, 0),
            )
        cells = []
        for c in frame.columns:
            cell = WriteOnlyCell(ws, value=c)
            cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="193749")
            cells.append(cell)
        ws.append(cells)
        for row in frame.itertuples(index=False, name=None):
            ws.append([None if pd.isna(x) else x for x in row])
    book.save(path)


def run():
    export_dir = study_report_dir("hospital_forecast")
    data = load_tables()
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
        }
    )
    dest = export_dir / "feature_engineering_report.pdf"
    draft = dest.with_suffix(".tmp.pdf")
    with PdfPages(
        draft,
        metadata={
            "Title": "Hospital electricity demand · Feature engineering and forecast calibration"
        },
    ) as pdf:
        for draw in [
            overview,
            surveillance,
            spatial,
            weather,
            calibration,
            trust,
            error_regimes,
            visits,
            ensemble_weather,
        ]:
            draw(pdf, data)
        protocol(pdf)
    os.replace(draft, dest)
    dest = export_dir / "feature_engineering_results.xlsx"
    draft = dest.with_suffix(".tmp.xlsx")
    workbook(data, draft)
    os.replace(draft, dest)


def ensemble_weather(pdf, d):
    f = heading(
        "Can weather members supply joint load scenarios?",
        "Ensemble copula coupling · Day-ahead trust peaks",
        "A warm or cold member can affect several hospitals at once. We rank the ten archived temperature members directly, transform each member through a fitted hospital load response, or add its estimated signal to a verified past-error path.",
    )
    methods = [
        ("iid", "Independent ranks"),
        ("historical", "Historical residuals"),
        ("direct_temperature", "Temperature ranks"),
        ("nearest_response", "Nearest-cell response"),
        ("located_response", "Selected-location response"),
        ("adjusted_residual", "Weather-adjusted residuals"),
        ("hybrid", "Weather + adjusted residuals"),
    ]
    rows = []
    for m, label in methods:
        v = [one(d["ecc_trust"], study=s, method=m) for s in COHORTS]
        rows.append(
            [
                label,
                *[
                    f"{getattr(r, k):.2f}"
                    for r in v
                    for k in ("peak_ncrps", "peak_coverage80", "peak_timing_mae_h")
                ],
            ]
        )
    table(
        f,
        [0.075, 0.505, 0.85, 0.207],
        ["Reordering method", "Main CRPS", "Cov. %", "Time h", "Mob. CRPS", "Cov. %", "Time h"],
        rows,
        [0.30, 0.135, 0.10, 0.10, 0.155, 0.105, 0.105],
    )
    head(f, 0.445, "Does the temperature signal add to an adjusted historical path?")
    rows = []
    for s, n in COHORTS.items():
        subset = choose(d["ecc_paired"], study=s, method="hybrid", reference="adjusted_residual")
        r = one(subset, metric="peak_ncrps")
        c = one(subset, metric="peak_coverage80")
        t = one(subset, metric="peak_timing_mae_h")
        rows.append(
            [n, f"{r.change:+.2f}", ci(r), f"{c.change:+.1f}", ci(c, 1), f"{t.change:+.2f}"]
        )
    table(
        f,
        [0.075, 0.284, 0.85, 0.104],
        ["Cohort", "Δ CRPS", "95% interval", "Δ cov. pp", "95% interval", "Δ timing h"],
        rows,
        [0.19, 0.13, 0.20, 0.14, 0.21, 0.13],
    )
    note(
        f,
        0.256,
        "The marginal Chronos distribution and ten members are identical across methods. The weather-aware models use previously estimated site relationships with heating, cooling and temperature change. The historical control uses the same donor dates as the hybrid.",
    )
    note(
        f,
        0.157,
        "Ten ranks give coarse tails. These estimates use a separate ten-member experiment; the 64-member historical comparisons on page six have a different ensemble resolution. The workbook includes donor dates, fitted weather responses and the independent-site control.",
    )
    end(pdf, f, 9)


if __name__ == "__main__":
    run()
