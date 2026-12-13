"""Coherent day-ahead forecasts for meters, sites and trusts: table and slide values.

Reads the scores of `code/scripts/hospital_forecast/probabilistic_hierarchy.py` and writes
`figures/coherent.pdf` and `coherent_values.tex`.
"""

import sys
from pathlib import Path

import pandas as pd
from figures_scorecard import table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/deck"))
import _deck as style  # noqa: E402

DATA = ROOT / "results/experiments/hospital_forecast/main/chronos3/large/hierarchy/probabilistic"
ROWS = {
    "direct": "Direct forecast at each level",
    "bu_independent": "Sum of independent meter draws",
    "bu_meter_paths": "Sum, own past day for each meter",
    "bu_site_days": "Sum, own past day for each site",
    "bu_shared_day": "Sum, one shared past day",
    "mint_shrink": "MinT-shrink of direct draws",
    "direct_peak": "Direct trust peak",
}


def main():
    style.setup()
    scores = pd.read_csv(DATA / "scores.csv").set_index(["level", "method"])
    peaks = pd.read_csv(DATA / "trust_scores.csv").pivot(
        index="method", columns="metric", values="change"
    )
    paired = pd.read_csv(DATA / "paired.csv").set_index(["level", "method", "reference"])
    peak_pairs = pd.read_csv(DATA / "trust_paired.csv").set_index(["method", "reference", "metric"])
    assert scores.loc[("trust", "direct"), "node_days"] == 433
    # The direct row uses the exact quantile scores of the hierarchy benchmark (slide 15).
    source = {m: "direct_exact" if m == "direct" else m for m in ROWS}
    frame = pd.DataFrame(index=list(ROWS))
    for level in ("meter", "site", "trust"):
        frame[level] = [
            scores.loc[(level, source[m]), "ncrps"]
            if (level, source[m]) in scores.index
            else float("nan")
            for m in ROWS
        ]
    frame["coverage"] = [
        scores.loc[("trust", source[m]), "coverage80"]
        if ("trust", source[m]) in scores.index
        else float("nan")
        for m in ROWS
    ]
    frame["peak"] = peaks.reindex(list(ROWS)).peak_crps_kwh.to_numpy()
    frame["peak_coverage"] = peaks.reindex(list(ROWS)).peak_coverage80.to_numpy()
    shown = frame.copy()
    for col, digits in [
        ("meter", 2),
        ("site", 2),
        ("trust", 2),
        ("coverage", 1),
        ("peak", 1),
        ("peak_coverage", 1),
    ]:
        shown[col] = [("–" if pd.isna(x) else f"{x:.{digits}f}") for x in frame[col]]
    table(
        shown.rename(index=ROWS),
        [
            "Day-ahead forecast",
            "Meter\nCRPS (%)",
            "Site\nCRPS (%)",
            "Trust\nCRPS (%)",
            "Trust 80%\ncoverage (%)",
            "Peak CRPS\n(kWh)",
            "80% peak\ncoverage (%)",
        ],
        [0.005, 0.425, 0.53, 0.635, 0.765, 0.87, 0.987],
        "coherent",
        "All rows except the direct forecasts are coherent: each site and trust scenario is the sum of its meter scenarios.",
    )
    gain = paired.loc[("trust", "bu_site_days", "direct")]
    mint = paired.loc[("trust", "mint_shrink", "bu_shared_day")]
    mint_meter = paired.loc[("meter", "mint_shrink", "direct")]
    peak_gain = peak_pairs.loc[("bu_site_days", "bu_independent", "peak_crps_kwh")]
    values = {
        "CohDirectTrust": f"{frame.loc['direct', 'trust']:.2f}",
        "CohSiteTrust": f"{frame.loc['bu_site_days', 'trust']:.2f}",
        "CohSiteGain": f"{-gain.change_pp:.2f}",
        "CohSiteGainLo": f"{-gain.hi:.2f}",
        "CohSiteGainHi": f"{-gain.lo:.2f}",
        "CohMintTrust": f"{frame.loc['mint_shrink', 'trust']:.2f}",
        "CohMintLoss": f"{mint.change_pp:.2f}",
        "CohMintLossLo": f"{mint.lo:.2f}",
        "CohMintLossHi": f"{mint.hi:.2f}",
        "CohMintMeterLoss": f"{mint_meter.change_pp:.2f}",
        "CohMintMeterCov": f"{scores.loc[('meter', 'mint_shrink'), 'coverage80']:.1f}",
        "CohMeterCov": f"{scores.loc[('meter', 'direct_exact'), 'coverage80']:.1f}",
        "CohIidPeak": f"{frame.loc['bu_independent', 'peak']:.0f}",
        "CohSitePeak": f"{frame.loc['bu_site_days', 'peak']:.0f}",
        "CohPeakGain": f"{-peak_gain.change:.0f}",
        "CohPeakGainLo": f"{-peak_gain.hi:.0f}",
        "CohPeakGainHi": f"{-peak_gain.lo:.0f}",
        "CohDirectPeak": f"{frame.loc['direct_peak', 'peak']:.0f}",
    }
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())
    (HERE / "coherent_values.tex").write_text(
        "% Written by figures_coherent.py from the probabilistic hierarchy scores.\n" + text
    )
    print(shown.rename(index=ROWS).to_string())
    print(text)


if __name__ == "__main__":
    main()
