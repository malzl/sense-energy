"""Publication supplement for portability, operating conditions and external validation."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from foundation_status import status
from matplotlib.backends.backend_pdf import PdfPages

from sense_energy.config import REPORTS_DIR, study_report_dir

OUT = REPORTS_DIR / "foundation_comparison"
MODELS = {"timestral": ("Timestral", "#ae502b", "o"), "t0gamma": ("T0-gamma", "#007776", "s")}


def sheet(title, note):
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), layout=None)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.82, bottom=0.13, wspace=0.32, hspace=0.64)
    fig.text(0.09, 0.94, title, fontsize=21, weight="bold", color="#203647")
    fig.text(0.09, 0.889, note, fontsize=10, color="#405361")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(labelsize=8)
    return fig, list(axes.flat)


def finish(pdf, fig, axes, titles, labels, footer):
    for ax, title, label in zip(axes, titles, labels, strict=True):
        ax.set_title(title, loc="left", size=12, weight="bold", pad=9)
        ax.set_ylabel(label, fontsize=9)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="best", fontsize=8, frameon=False)
    fig.text(0.09, 0.045, footer, fontsize=9, color="#405361", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def line(ax, x, y, m):
    name, color, marker = MODELS[m]
    ax.plot(x, y, label=name, color=color, marker=marker, lw=1.9, ms=4.5)


def run():
    import json

    export_dir = study_report_dir("foundation_comparison")
    with TemporaryDirectory(dir=export_dir) as temp:
        path = Path(temp) / "experiment_atlas.pdf"
        with PdfPages(path) as pdf:
            fig, ax = sheet(
                "How much recent information does a forecast need?",
                "T0-gamma and Timestral are comparators to Chronos-2. These panels show their accuracy on the original 91-site benchmark, weighting sites equally.",
            )
            for m in MODELS:
                bench = pd.read_csv(OUT / "benchmark_site_pooled.csv").set_index("model")
                p = OUT / f"{m}_context_scores.csv"
                if p.exists():
                    ctx = pd.read_csv(p)
                    x = pd.Series(
                        dict(
                            zip(
                                ctx.model.str.removeprefix("ctx").astype(int),
                                100 * ctx.nmae,
                                strict=True,
                            )
                        )
                    )
                    x.loc[2016] = 100 * bench.loc[m, "nmae"]
                    x = x.sort_index()
                    line(ax[0], x.index / 48, x, m)
                p = OUT / f"{m}_meter_latency.json"
                if p.exists():
                    data = json.loads(p.read_text())
                    line(ax[1], [0, 24, 48], [data[f"strict_{h}h"]["mean"] for h in (0, 24, 48)], m)
                for a, tag, col in (
                    (2, "issue_error", "nmae_pct"),
                    (3, "issue_value", "captured_pct"),
                ):
                    p = OUT / f"anatomy_{m}/{tag}.csv"
                    if p.exists():
                        df = pd.read_csv(p).query("group=='all sites'").set_index("issue")
                        values = df.loc[
                            ["16:30 the day before", "00:00 on the day", "06:00 on the day"], col
                        ]
                        line(ax[a], ["16:30 prior day", "00:00", "06:00"], values, m)
            ax[0].set_xscale("log", base=2)
            ax[0].set_xticks([1, 3, 7, 14, 42, 84, 168], ["1", "3", "7", "14", "42", "84", "168"])
            ax[0].set_xlabel("Available local history (days)")
            ax[1].set_xlabel("Simulated delivery delay (hours)")
            ax[1].set_xticks([0, 24, 48])
            finish(
                pdf,
                fig,
                ax,
                [
                    "Forecast accuracy by history length",
                    "Delayed delivery of original meter readings",
                    "Error on the common morning-to-night horizon",
                    "Battery plan updated at each issue",
                ],
                [
                    "Site nMAE (%)",
                    "Site nMAE (%)",
                    "Site nMAE (%)",
                    "Attainable peak cut captured (%)",
                ],
                "The delivery experiment uses original readings at every contributing meter. The issue-time battery uses the remaining charge and the peak already reached.",
            )

            fig, ax = sheet(
                "Where do the findings travel?",
                "The public external test includes 18 national European series and 19 PJM zones. All models receive the target day’s observed temperature.",
            )
            for m in MODELS:
                f = pd.read_csv(OUT / f"{m}_esdf_comparison.csv")
                for i, region in enumerate(("europe", "pjm")):
                    q = f[f.region.eq(region) & f.subset.eq("all test days")].set_index("model")
                    line(
                        ax[i],
                        [7, 28],
                        [q.loc[f"{m}, {n} days", "mae_vs_esdf_pct"] for n in (7, 28)],
                        m,
                    )
                    ax[i].set_xticks([7, 28])
                    ax[i].set_xlabel("Local history (days)")
                g = (
                    pd.read_csv(OUT / f"{m}_embedding_ridge.csv")
                    .query("representation==@m")
                    .set_index("target")
                )
                line(
                    ax[2], ["Heat", "Cold", "Sunshine"], g.loc[["heat", "cold", "sun"], "r2_oof"], m
                )
                p = OUT / f"{m}_trust_curve_summary.csv"
                if p.exists():
                    q = (
                        pd.read_csv(p)
                        .query("scope=='all' and metric=='peak_nmae_pct' and method==@m+'_6w'")
                        .set_index("route")
                    )
                    line(
                        ax[3],
                        ["Sum site forecasts", "Forecast trust total"],
                        q.loc[["bottom_up", "direct"], "estimate"],
                        m,
                    )
            for a in ax[:3]:
                a.axhline(0, color="#666", lw=0.8)
            finish(
                pdf,
                fig,
                ax,
                [
                    "Europe • all test days",
                    "PJM • all test days",
                    "Can demand embeddings predict weather response?",
                    "Held-out trust peak size • six weeks",
                ],
                [
                    "MAE change vs ESDF (%)",
                    "MAE change vs ESDF (%)",
                    "Site-fold ridge regression R²",
                    "Trust peak nMAE (%)",
                ],
                "Negative MAE change favours the new model. Representation probes use the original site folds. The direct and summed routes share 1,353 trust-days.",
            )

            fig, ax = sheet(
                "How do the models respond to operational conditions?",
                "Forecasts use the original benchmark dates unless a panel specifies the full record. Date, cohort and denominator vary by experiment.",
            )
            for m in MODELS:
                p = OUT / f"anatomy_{m}/heat_day_classes.csv"
                if p.exists():
                    q = pd.read_csv(p)
                    x = q[q.model.eq(m + "_ifs")].set_index("day_class")
                    line(
                        ax[0],
                        ["≤2°C mean", "25–28°C max", "≥28°C max"],
                        100 * x.loc[["at or below 2 °C", "25–28 °C", "28 °C and above"], "nmae"],
                        m,
                    )
                groups = []
                scores = []
                for level in ("meter", "site", "trust", "region", "total"):
                    p = OUT / f"benchmark_{level}_pooled.csv"
                    if p.exists():
                        q = pd.read_csv(p).set_index("model")
                        if m + "_ifs" in q.index:
                            groups.append(level)
                            scores.append(100 * q.loc[m + "_ifs", "nmae"])
                line(ax[1], groups, scores, m)
                p = OUT / f"{m}_joint_chp_strata_scores.csv"
                if p.exists():
                    q = pd.read_csv(OUT / "benchmark_site_pooled.csv").set_index("model")
                    line(
                        ax[2],
                        ["Separate", "Joint", "Joint within CHP flag"],
                        100
                        * np.array(
                            [
                                q.loc[m, "nmae"],
                                pd.read_csv(OUT / f"{m}_joint_scores.csv").nmae.iloc[0],
                                pd.read_csv(p).nmae.iloc[0],
                            ]
                        ),
                        m,
                    )
                modes = []
                native = []
                corrected = []
                for w, label in (("none", "History"), ("ifs", "IFS")):
                    p = OUT / f"detail_{m}_{w}/special_all.csv"
                    if p.exists():
                        r = pd.read_csv(p).iloc[0]
                        modes.append(label)
                        native.append(r.nmae_all_days_pct)
                        corrected.append(r.nmae_rule_on_bank_holidays_pct)
                if modes:
                    x = np.arange(len(modes)) + (0 if m == "timestral" else 0.18)
                    ax[3].bar(
                        x,
                        np.array(corrected) - native,
                        width=0.17,
                        label=MODELS[m][0],
                        color=MODELS[m][1],
                    )
                    ax[3].set_xticks(np.arange(len(modes)) + 0.09, modes)
            finish(
                pdf,
                fig,
                ax,
                [
                    "IFS forecast at temperature extremes",
                    "Direct forecasts at each aggregation level",
                    "Independent or joint inference across hospitals",
                    "Bank-holiday correction • full record",
                ],
                [
                    "Site nMAE (%)",
                    "Mean series nMAE (%)",
                    "Site nMAE (%)",
                    "Change in all-day nMAE (pp)",
                ],
                "CHP refers to on-site combined heat and power. The native joint models can share demand histories within the same CHP category. The holiday rule uses a previous holiday’s forecast error.",
            )

            fig, ax = sheet(
                "Weather uncertainty and battery dispatch",
                "Full-record and ensemble results appear as their complete scoring tables become available. The 51-member experiment uses 69 forecast origins.",
            )
            for m in MODELS:
                for i, tag, variants in (
                    (0, "members", ("ifs_mean", "ifs_control", "ifs_mixture")),
                    (1, "split", ("split", "fc_only")),
                ):
                    p = OUT / f"{m}_full_{tag}_weather.csv"
                    if p.exists():
                        q = pd.read_csv(p).set_index("model")
                        line(
                            ax[i],
                            [
                                {
                                    "ifs_mean": "Mean",
                                    "ifs_control": "Control",
                                    "ifs_mixture": "Mixture",
                                    "split": "Separate obs. + fc.",
                                    "fc_only": "Forecast past",
                                }[v]
                                for v in variants
                            ],
                            100 * q.loc[list(variants), "nmae"],
                            m,
                        )
                p = OUT / f"{m}_member_spread_skill.csv"
                if p.exists():
                    q = pd.read_csv(p)
                    line(ax[2], q.spread_pct, q.mae_pct, m)
                modes = []
                vals = []
                for w, label in (("none", "History"), ("ifs", "IFS")):
                    p = OUT / f"periods_{m}_{w}.csv"
                    if p.exists():
                        q = pd.read_csv(p)
                        q = q[q.model.eq(m + "_" + w) & q.window.eq("whole record")]
                        if len(q):
                            modes.append(label)
                            vals.append(q.captured_point_pct.iloc[0])
                if modes:
                    line(ax[3], modes, vals, m)
            for a in ax:
                if not a.has_data():
                    a.set_axis_off()
                    a.text(
                        0.03, 0.45, "Full run in progress", transform=a.transAxes, color="#5a6870"
                    )
            ax[2].set_xlabel("Member spread (% of mean demand)")
            finish(
                pdf,
                fig,
                ax,
                [
                    "Forecast-weather input • all 51 members",
                    "Which past weather feeds the forecast?",
                    "Spread and error of member medians",
                    "Battery capture over the electricity record",
                ],
                [
                    "Site nMAE (%)",
                    "Site nMAE (%)",
                    "Member-mean absolute error (%)",
                    "Attainable peak cut captured (%)",
                ],
                "The mixture averages the 51 predictive distributions. Control uses the unperturbed member. Every member’s median contributes to the spread analysis.",
            )
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(
                0.07, 0.935, "Replication inventory", fontsize=21, weight="bold", color="#203647"
            )
            fig.text(
                0.07,
                0.89,
                "Each check requires its output on disk. The accompanying run_status.json records archive counts and individual analyses.",
                fontsize=10,
            )
            st = status()["models"]
            items = list(st["timestral"]["completed"])
            n = (len(items) + 1) // 2
            for i, label in enumerate(items):
                col, row = divmod(i, n)
                x = 0.07 + 0.48 * col
                y = 0.801 - row * 0.033
                title = label.replace("_", " ").replace("base and ifs", "history and IFS")
                fig.text(x, y, title[:49], fontsize=7.1)
                for j, m in enumerate(MODELS):
                    ok = st[m]["completed"][label]
                    fig.text(
                        x + 0.34 + j * 0.063,
                        y,
                        "done" if ok else "pending",
                        fontsize=7,
                        color=("#006e73" if ok else "#a44a22"),
                    )
            for x in (0.07, 0.55):
                fig.text(x + 0.326, 0.84, "Timestral    T0-gamma", fontsize=8, weight="bold")
            fig.text(
                0.07,
                0.087,
                "Independent analyses retain their original inputs: estate inventories, weather attribution, collision linkage, physical battery constraints and tariff calculations.",
                fontsize=9,
            )
            pdf.savefig(fig)
            plt.close(fig)
        path.replace(export_dir / "experiment_atlas.pdf")


if __name__ == "__main__":
    run()
