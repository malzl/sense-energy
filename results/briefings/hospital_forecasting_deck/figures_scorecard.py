"""Draw verification scorecards and write the slide values from the same tables."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

STUDY = ROOT / "results/experiments/hospital_forecast/main"


def table(frame, headers, positions, file, note):
    fig = plt.figure(figsize=(145.6 * style.MM, 52.6 * style.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, label in zip(positions, headers, strict=True):
        ax.text(
            x,
            0.93,
            label,
            va="center",
            ha="left" if x == 0.005 else "right",
            fontsize=6.9,
            color=style.BLUE,
            weight="bold",
        )
    ax.axhline(0.82, color=style.ASH, lw=0.6)
    for i, (name, values) in enumerate(frame.iterrows()):
        y = 0.75 - i * (0.59 / max(1, len(frame) - 1))
        ax.text(positions[0], y, name, fontsize=7.1, va="center")
        for x, value in zip(positions[1:], values, strict=True):
            ax.text(x, y, value, fontsize=7.2, ha="right", va="center")
    ax.text(0.005, 0.02, note, fontsize=6.2, va="bottom", color=style.ASH)
    fig.savefig(HERE / f"figures/{file}.pdf", metadata={"Title": file, "CreationDate": None})
    plt.close(fig)


def main():
    style.setup()
    directory = STUDY / "classic_benchmark/proper_scores"
    scores = pd.read_csv(directory / "scores.csv").set_index(["lead", "model"])
    labels = {
        "weekly_persistence": "Weekly persistence",
        "lear": "LEAR model",
        "lgb_q_calendar": "Tree-based model",
        "chronos2_c8192": "Chronos-2",
        "t0gamma_all_history": "T0-gamma",
        "timestral_c32768": "Timestral",
        "chronos3_c32768": "Chronos-3 Base",
        "large_c32768": "Chronos-3 Large",
    }
    cols = ["crps_kwh", "mae_kwh", "interval_score80_kwh", "p90_pinball_kwh", "brier"]
    card = scores.loc[1].loc[list(labels), cols].rename(index=labels)
    formatted = card.map(lambda x: f"{x:.2f}")
    formatted["brier"] = card.brier.map(lambda x: f"{x:.3f}")
    table(
        formatted,
        [
            "Day-ahead forecast",
            "CRPS",
            "Median MAE",
            "80% interval\nscore",
            "90th percentile\nloss",
            "Brier\nscore",
        ],
        [0.005, 0.369, 0.53, 0.69, 0.855, 0.985],
        "scorecard",
        "Demand scores are in kWh per half-hour. Brier scores the probability of exceeding the site's training 90th percentile.",
    )

    folder = STUDY / "epicl/trust_copula/large_donor_check/native_scores_512"
    joint = pd.read_csv(folder / "scores.csv").pivot(
        index="method", columns="metric", values="change"
    )
    jl = {
        "large_iid": "Independent half-hours and sites",
        "large_empirical_time": "One past day for each site",
        "large_empirical": "One shared past day",
        "large_labels_large_features": "EpICL joint draws",
        "direct_c32768": "Direct trust peak",
    }
    j = (
        joint.loc[
            list(jl),
            [
                "path_energy",
                "peak_crps_kwh",
                "peak_mae_kwh",
                "peak_coverage80",
                "peak_timing_mae_h",
            ],
        ]
        .rename(index=jl)
        .copy()
    )
    j["path_energy"] *= 100
    j = j.map(lambda x: "–" if pd.isna(x) else f"{x:.2f}")
    table(
        j,
        [
            "Trust forecast",
            "Path energy\nscore (%)",
            "Peak CRPS\n(kWh)",
            "Peak MAE\n(kWh)",
            "80% peak\ncoverage (%)",
            "Timing MAE\n(hours)",
        ],
        [0.005, 0.416, 0.55, 0.69, 0.845, 0.987],
        "joint_scores",
        "Path energy scores all 48 trust totals together. The direct peak head issues a distribution for peak size.",
    )

    history = (
        pd.read_csv(STUDY / "epicl/site_history/scores.csv")
        .query("method=='epicl'")
        .set_index("arm")
    )
    hl = {
        "two_weeks": "2 recent weeks",
        "six_weeks": "6 recent weeks",
        "twelve_weeks": "12 recent weeks",
        "spread_same_count": "2 weeks of labels spread over 12",
        "all_available": "All available history",
    }
    h = history.loc[
        list(hl), ["median_context", "ncrps", "nmae", "coverage80", "epistemic_share_pct"]
    ].rename(index=hl)
    h = h.map(lambda x: f"{x:.1f}")
    table(
        h,
        [
            "Local history",
            "Median days\nobserved",
            "CRPS\n(%)",
            "MAE\n(%)",
            "80% interval\ncoverage (%)",
            "Epistemic share\nof variance (%)",
        ],
        [0.005, 0.44, 0.55, 0.65, 0.82, 0.99],
        "epicl_history",
        "Each site has equal weight in scaled CRPS and MAE. Coverage counts the 765 site-days.",
    )
    pairs = pd.read_csv(directory / "paired.csv").set_index(
        ["lead", "model", "reference", "metric"]
    )
    contrast = pairs.loc[(14, "large_c32768", "large_c672", "site_ncrps")]
    size = pairs.loc[(14, "chronos3_c32768", "large_c32768", "site_ncrps")]
    q = joint.loc["large_labels_large_features"]
    groups = (
        pd.read_csv(STUDY / "chronos3/large/site_groups/native/group_scores.csv")
        .query("lead==1 and model=='large_c32768'")
        .set_index(["grouping", "group"])
    )
    clusters = groups.xs("cluster").query("sites>1").sort_values("training_weekend_weekday_pct")
    hierarchy = STUDY / "chronos3/large/hierarchy/native"
    trust = pd.read_csv(hierarchy / "scores.csv").query("lead == 1 and level == 'trust'")
    trust = trust.set_index("method")
    gain = (
        pd.read_csv(hierarchy / "paired.csv")
        .query(
            "lead == 1 and level == 'trust' and method == 'sum_sites' "
            "and reference == 'direct' and metric == 'nmae'"
        )
        .iloc[0]
    )
    cancelled = pd.read_csv(hierarchy / "cancellation.csv").query("lead == 1 and level == 'trust'")
    vals = {
        "FullLargeDay": scores.loc[(1, "large_c32768"), "site_ncrps"],
        "FullLargeFortnight": scores.loc[(14, "large_c32768"), "site_ncrps"],
        "ShortLargeFortnight": scores.loc[(14, "large_c672"), "site_ncrps"],
        "FullTimestralFortnight": scores.loc[(14, "timestral_c32768"), "site_ncrps"],
        "PairFortnight": scores.loc[(14, "fixed_pair"), "site_ncrps"],
        "FullTFortnight": scores.loc[(14, "t0gamma_all_history"), "site_ncrps"],
        "ShortTFortnight": scores.loc[(14, "t0gamma_c672"), "site_ncrps"],
        "HistGain": -contrast.change,
        "HistLow": -contrast.hi,
        "HistHigh": -contrast.lo,
        "SizeDiff": size.change,
        "SizeLo": size.lo,
        "SizeHi": size.hi,
        "EpPeakCov": q.peak_coverage80,
        "IidPeakCov": joint.loc["large_iid", "peak_coverage80"],
        "IidHhCov": joint.loc["large_iid", "aggregate_coverage80"],
        "SharedPeakCov": joint.loc["large_empirical", "peak_coverage80"],
        "DayClinicScore": groups.loc[
            ("type", "Day hospital or community clinic without beds"), "site_ncrps"
        ],
        "AcuteScore": groups.loc[("type", "General acute hospital"), "site_ncrps"],
        "LowestWeekendScore": clusters.site_ncrps.iloc[0],
        "HighestWeekendScore": clusters.site_ncrps.iloc[-1],
        "LowBandScore": groups.loc[("dec", "A–C"), "site_ncrps"],
        "HighBandScore": groups.loc[("dec", "E–G"), "site_ncrps"],
        "FullFortnightCover": scores.loc[(14, "large_c32768"), "coverage80"],
        "ShortFortnightCover": scores.loc[(14, "large_c672"), "coverage80"],
        "TreeFortnightCover": scores.loc[(14, "lgb_q_calendar"), "coverage80"],
        "TrustDirectError": trust.loc["direct", "nmae"],
        "TrustSumError": trust.loc["sum_sites", "nmae"],
        "TrustGain": -gain.change_pp,
        "TrustGainLo": -gain.hi,
        "TrustGainHi": -gain.lo,
        "CancelledError": cancelled.cancelled_pct.item(),
    }
    (HERE / "verification_values.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + f"{v:.2f}" + "}\n" for k, v in vals.items())
    )


if __name__ == "__main__":
    main()
