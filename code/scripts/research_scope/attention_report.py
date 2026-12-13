"""Write matched, date-blocked results and the attention-steering research note."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from attention_cases import OUT
from matplotlib.backends.backend_pdf import PdfPages

from sense_energy.config import study_report_dir

NAMES = {"chronos2": "Chronos-2", "t0gamma": "T0-gamma", "timestral": "Timestral"}
COLORS = {"chronos2": "#356a99", "t0gamma": "#007773", "timestral": "#ac512d"}


def interval(series, block=9):
    a = series.to_numpy()
    n = len(a)
    rng = np.random.default_rng(261126)
    starts = rng.integers(n, size=(4000, (n + block - 1) // block))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    return (a.mean(), *np.quantile(a[idx].mean(axis=1), [0.025, 0.975]))


def contrast(rows, m, df, arm, ref, label):
    keys = ["day", "site"]
    wide = df[df.arm.isin([arm, ref])].pivot(index=keys, columns="arm", values="pinball_pct")
    if wide.isna().any().any():
        raise ValueError(f"Unmatched paired observations {arm} {ref}")
    delta = (wide[arm] - wide[ref]).groupby(level="day").mean()
    mean, lo, hi = interval(delta)
    rows.append(
        dict(
            model=m,
            comparison=label,
            arm=arm,
            reference=ref,
            hospital_days=len(wide),
            origins=len(delta),
            difference=mean,
            lo=lo,
            hi=hi,
            lo_5=interval(delta, 5)[1],
            hi_5=interval(delta, 5)[2],
            lo_14=interval(delta, 14)[1],
            hi_14=interval(delta, 14)[2],
        )
    )


def textpage(pdf, title, paragraphs):
    import textwrap

    f = plt.figure(figsize=(8.27, 11.69))
    f.text(0.09, 0.92, title, fontsize=20, color="#19394a", weight="bold")
    y = 0.86
    for heading, paragraph in paragraphs:
        f.text(0.09, y, heading, fontsize=12, weight="bold", color="#19394a")
        txt = textwrap.fill(paragraph, 96)
        f.text(0.09, y - 0.02, txt, fontsize=10, va="top", linespacing=1.5)
        y -= 0.065 + 0.019 * len(txt.splitlines())
    pdf.savefig(f)
    plt.close(f)


def run():
    pairs = []
    overall = []
    leads = []
    teachers = []
    for m in NAMES:
        raw = pd.read_parquet(OUT / f"{m}_scores.parquet")
        students = pd.read_parquet(OUT / f"{m}_student_scores.parquet")
        external = pd.read_parquet(OUT / f"{m}_external_scores.parquet")
        df = pd.concat([raw, students, external], ignore_index=True)
        metrics = [
            "pinball_pct",
            "mae_pct",
            "coverage_pct",
            "upper_pinball_pct",
            "width_pct",
            "quantile_move_pct",
            "peak_error_pct",
            "peak_timing_hours",
        ]
        means = (
            df.groupby(["arm", "day"])[metrics]
            .mean()
            .groupby("arm")
            .mean()
            .reset_index()
            .assign(model=m)
        )
        overall.append(means)
        for arm, ref, label in (
            ("biased", "native", "Selected bias vs native"),
            ("fixed_double_odds", "native", "Double odds vs native"),
            ("wrong_fixed", "fixed_double_odds", "Wrong vs chosen donor • double odds"),
            ("external", "native", "Selected external blend vs native"),
            ("strong_external", "native", "Confidence-gated external vs native"),
            ("biased", "strong_external", "Selected bias vs best external control"),
            ("biased", "external", "Selected bias vs selected external blend"),
            ("seasonal_analogue", "weekly", "Retrieved vs last eligible week"),
            ("top_half_heads", "random_half_heads", "Top vs random heads"),
            ("wrong_top_half_heads", "top_half_heads", "Wrong vs chosen donor • top heads"),
            ("two_view_prompted", "forecast_only_prompted", "Two-view vs supervised • prompted"),
            ("two_view_ordinary", "forecast_only_ordinary", "Two-view vs supervised • ordinary"),
            (
                "two_view_prompted",
                "ungated_distillation_prompted",
                "Two-view vs ungated distillation",
            ),
            ("two_view_wrong", "two_view_prompted", "Two-view • wrong vs chosen donor"),
            ("two_view_prompted", "two_view_random", "Two-view • top vs random heads"),
            ("two_view_prompted", "native", "Two-view prompted vs native"),
            ("two_view_ordinary", "native", "Two-view ordinary vs native"),
        ):
            contrast(pairs, m, df, arm, ref, label)
        placebo = pd.read_parquet(OUT / f"{m}_mass_matched.parquet")
        contrast(
            pairs,
            m,
            placebo,
            "mass_matched_wrong",
            "fixed_double_odds",
            "Mass-matched wrong vs chosen donor",
        )
        balance = pd.read_parquet(OUT / f"{m}_placebo_balance.parquet")
        z = balance[balance.equal_size_alternative]
        info = json.loads((OUT / f"{m}_students.json").read_text())
        teachers.append(
            dict(
                model=m,
                params=info["parameters_per_student"],
                teacher_gap_pct=info["mean_teacher_gap_pct"],
                teacher_gap_over_1pct=info["teacher_gap_above_1pct_fraction"],
                placebo_tasks=len(z),
                mean_absolute_mass_mismatch_pp=100
                * (z.native_mass - z.alternative_mass).abs().mean(),
            )
        )
        lead = pd.read_parquet(OUT / f"{m}_lead_scores.parquet")
        # The mass-matched comparison requires its own common subset.
        lead = lead[lead.matched]
        leads.append(
            lead.groupby(["arm", "local_hours", "day"])[
                ["pinball_pct", "coverage_pct", "width_pct"]
            ]
            .mean()
            .groupby(["arm", "local_hours"])
            .mean()
            .reset_index()
            .assign(model=m)
        )
    p = pd.DataFrame(pairs)
    r = pd.concat(overall, ignore_index=True)
    r.to_csv(OUT / "test_summary.csv", index=False)
    p.to_csv(OUT / "paired_contrasts.csv", index=False)
    pd.concat(leads).to_csv(OUT / "horizon_scores.csv", index=False)
    pd.DataFrame(teachers).to_csv(OUT / "teacher_and_placebo_checks.csv", index=False)
    export_dir = study_report_dir("attention_steering")
    with TemporaryDirectory(dir=export_dir) as temp:
        path = Path(temp) / "attention_steering.pdf"
        with PdfPages(path) as pdf:

            def caption(m, comparison):
                d = p[(p.model == m) & (p.comparison == comparison)].iloc[0]
                return f"{NAMES[m]} {d.difference:+.4f} [{d.lo:+.4f}, {d.hi:+.4f}]"

            labels = pd.read_parquet(OUT / "cases.parquet")
            test = labels[labels.split.eq("test")]
            textpage(
                pdf,
                "Steering forecasts toward a past day",
                [
                    (
                        "Design",
                        f"We tested Chronos-2 and comparators T0-gamma and Timestral on {len(test):,} complete hospital-days at {test.site.nunique()} sites on {test.day.nunique()} dates from June 2025 through May 2026. At 16:30 local time, a donor was chosen among the past five matching weekdays by similarity of the 24 hours ending at issue. All donor readings had matured. The target was next day’s 48 half-hours.",
                    ),
                    (
                        "What changed",
                        "Within the final temporal attention layer, a logit bias changes how much each forecast query reads the historical patches overlapping the donor continuation. An external correction moves the native median toward that continuation and translates the other quantiles equally. A stronger external control also fits a confidence gate with and without a level adjustment on training origins, then selects among these and the scalar blend on development origins. Both routes use the same retrieved day. Native patches include their boundary observations.",
                    ),
                    (
                        "Primary test",
                        "The outcome is pinball loss across nine quantiles and all 48 leads, divided by mean observed load in the six-week context and multiplied by 100. Sites receive equal weight within issue, then issues receive equal weight. Differences below zero favour the intervention. Intervals resample nine consecutive issues together, preserving simultaneous hospital outcomes.",
                    ),
                    (
                        "Fixed-checkpoint results",
                        "Doubling attention odds on the retrieved day improved none of the three models. Development selected zero bias for Chronos-2. Changes in held-out normalized loss for the selected bias were "
                        + ", ".join(caption(m, "Selected bias vs native") for m in NAMES)
                        + ".",
                    ),
                    (
                        "Does two-view training help?",
                        "For Chronos-2 the paired interval included zero. T0-gamma improved over its forecast-only gated student and Timestral worsened. Paired differences were "
                        + ", ".join(caption(m, "Two-view vs supervised • prompted") for m in NAMES)
                        + ". Every prompted two-view student still scored worse than its unchanged backbone.",
                    ),
                    (
                        "Claim boundary",
                        "These are exploratory retrospective tests on one electricity estate, one historical evidence rule and one temporal layer. Every student used local training labels. Explicit development selection, separated raw history windows and locked test scoring control within-study tuning. Pretraining exposure and operational meter receipt times are unknown.",
                    ),
                ],
            )
            for title, comparisons in [
                (
                    "Retrieval and internal steering",
                    [
                        "Selected bias vs native",
                        "Double odds vs native",
                        "Confidence-gated external vs native",
                        "Selected bias vs best external control",
                        "Mass-matched wrong vs chosen donor",
                        "Top vs random heads",
                    ],
                ),
                (
                    "Does the two-view objective improve forecasts?",
                    [
                        "Two-view vs supervised • prompted",
                        "Two-view vs supervised • ordinary",
                        "Two-view vs ungated distillation",
                        "Two-view • wrong vs chosen donor",
                        "Two-view • top vs random heads",
                        "Two-view prompted vs native",
                    ],
                ),
            ]:
                f, axs = plt.subplots(3, 2, figsize=(11.69, 8.27))
                f.subplots_adjust(
                    top=0.83, bottom=0.12, left=0.13, right=0.98, hspace=0.69, wspace=0.5
                )
                f.text(0.08, 0.92, title, weight="bold", fontsize=20, color="#19394a")
                f.text(
                    0.08,
                    0.873,
                    "Held-out change in normalized pinball loss (percentage points). Each panel has its own horizontal scale.",
                    fontsize=10,
                )
                for ax, lab in zip(axs.flat, comparisons, strict=True):
                    for i, m in enumerate(NAMES):
                        row = p[(p.model == m) & (p.comparison == lab)].iloc[0]
                        ax.plot([row.lo, row.hi], [i, i], color=COLORS[m], lw=2)
                        ax.scatter(row.difference, i, color=COLORS[m], s=22, zorder=3)
                    ax.axvline(0, color="#68727a", lw=0.7)
                    ax.set_yticks(range(3), list(NAMES.values()), fontsize=8)
                    ax.invert_yaxis()
                    ax.set_title(lab, loc="left", fontsize=10, weight="bold")
                    ax.spines[["top", "right", "left"]].set_visible(False)
                    ax.tick_params(axis="x", labelsize=8)
                f.text(
                    0.08,
                    0.037,
                    "Points are paired mean differences. Whiskers are 95% circular date-block bootstrap intervals. Secondary contrasts are exploratory.",
                    fontsize=9,
                )
                pdf.savefig(f)
                plt.close(f)
            textpage(
                pdf,
                "Mechanism and controls",
                [
                    (
                        "Native tensors",
                        "The operator edits the native scaled dot-product attention call inside the final temporal layer. It preserves valid-key masks and the checkpoint’s query/key scale. T0 starts forecasting at the last context patch. Timestral preserves both symmetry passes. Chronos retains its register token. Zero-bias, constant-logit and projected value-vector diagnostics are saved per checkpoint.",
                    ),
                    (
                        "Matched students",
                        "One bounded output gain per head is fitted in each objective (8 or 12 parameters). Every student sees the same 1,585 training hospital-days in the same minibatches, with the same optimizer and perturbations. Forecast-only uses ordinary and top-half-head pinball losses. Two-view adds Huber matching to frozen donor-only and donor-hidden teachers on the original time grid. Ungated distillation directs both auxiliary losses to the ordinary forecast. All teacher and student forecasts are compared in common units.",
                    ),
                    (
                        "Restricted-view teachers",
                        ", ".join(
                            f"{NAMES[t['model']]} {t['teacher_gap_pct']:.1f}%" for t in teachers
                        )
                        + " mean absolute difference between the two teacher quantile grids, relative to mean historical load. Teacher forecasts on sparse histories can still be poor.",
                    ),
                    (
                        "Wrong and random controls",
                        "The farthest eligible same-weekday match and a second alternative matched on patch count and native attention mass test region identity. For each case, the latter is the closest mass among the available alternatives with equal patch count. Baseline-mass balance and retained sample sizes are saved. Random gates select a fixed seeded half of the heads with the same scaling as the prompted gate.",
                    ),
                    (
                        "Synthetic control",
                        "In 256 generated contexts, a visible marker selects one of two mature continuations. Separate scenarios permute the marker, reverse the future relation or generate a neutral independent future. Each checkpoint’s synthetic table records forecast loss, coverage and marker-directed movement. The external marker readout checks that the injected signal is recoverable.",
                    ),
                    (
                        "Artifacts",
                        "test_summary.csv reports absolute scores and calibration. paired_contrasts.csv includes five-, nine- and fourteen-issue block sensitivities. horizon_scores.csv compares all four six-hour forecast windows. The design, frozen operator checks, runtime timings, development grids and learned parameters accompany the case-level scores.",
                    ),
                ],
            )
        path.replace(export_dir / "attention_steering.pdf")


if __name__ == "__main__":
    run()
