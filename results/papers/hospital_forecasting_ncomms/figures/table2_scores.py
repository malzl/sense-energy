"""Table 2: scores of the 13 models on the same test readings; writes ``table2_scores.tex``.

Every number comes from the scorecard (``proper_scores/scores.csv``): 239,703 readings, 77 sites,
69 dates. Rows in the paper's order with a rule between the three families. Columns: site-scaled
CRPS (%) at the five leads; then, one day ahead, site-scaled MAE of the median (%), CRPS (kWh, mean
over readings), coverage of the 80% interval (% of readings, limits included) and the number of
probability levels that enter the CRPS. Bold: the lowest value of a score column at the printed
precision (two decimals), so a tie prints two bold values. Coverage and levels are not ranked.
The plain values go to ``figures/table2_scores_data.csv``.
"""

import _fig3 as F
import _paper as P

SCORE_DIGITS = 2


def cell(value, best, digits=SCORE_DIGITS):
    text = f"{value:.{digits}f}"
    return rf"\textbf{{{text}}}" if round(value, digits) == round(best, digits) else text


def main():
    scores = F.scorecard()
    crps = scores.pivot(index="model", columns="lead", values="site_ncrps").loc[list(P.MODELS)]
    day = scores[scores.lead.eq(1)].set_index("model").loc[list(P.MODELS)]
    lines = [
        r"\begin{table}[t]",
        r"\centering\footnotesize",
        r"\caption{\textbf{Scores of the 13 forecasts on the same test readings.} "
        r"All forecasts were scored on the same 239,703 half-hourly readings at 77 sites on 69 "
        r"test dates. Site-scaled CRPS: the summed CRPS of a site divided by its summed import on "
        r"the scored readings, then the mean over the 77 sites. Site-scaled MAE: the same with "
        r"the absolute error of the forecast median. CRPS in kWh is the mean over readings, so "
        r"large sites weigh more, and one site enters with one meter counted twice. Coverage: "
        r"share of readings inside the 10th to 90th forecast percentile, limits included. "
        r"Levels: number of probability levels of the issued distribution that enter the CRPS. "
        r"Rules separate the simple rules, the models trained on these sites and the pretrained "
        r"foundation models, which were used without training on these sites. Bold marks the "
        r"lowest value of each score column to two decimals.}",
        r"\label{tab:scores}",
        r"\begin{tabular}{@{}l rrrrr rrrr@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Site-scaled CRPS (\%), by lead in days} "
        r"& \multicolumn{4}{c}{One day ahead} \\",
        r"\cmidrule(lr){2-6}\cmidrule(l){7-10}",
        r"Forecast & 1 & 2 & 3 & 7 & 14 & \shortstack[r]{Site-scaled\\MAE (\%)} & "
        r"\shortstack[r]{CRPS\\(kWh)} & \shortstack[r]{Coverage of 80\%\\interval (\%)} & Levels \\",
        r"\midrule",
    ]
    previous = None
    for model, (name, role, _) in P.MODELS.items():
        if previous is not None and role != previous:
            lines.append(r"\midrule")
        previous = role
        cells = [cell(crps.loc[model, k], crps[k].min()) for k in P.LEADS]
        cells.append(cell(day.site_nmae[model], day.site_nmae.min()))
        cells.append(cell(day.crps_kwh[model], day.crps_kwh.min()))
        cells.append(f"{day.coverage80[model]:.1f}")
        cells.append(f"{int(day.knots[model])}")
        lines.append(" & ".join([name, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path = P.PAPER / "table2_scores.tex"
    path.write_text("\n".join(lines))
    print("tex  ", path)

    data = crps.rename(columns=lambda k: f"site_scaled_crps_pct_{k}d")
    data["site_scaled_mae_pct_1d"] = day.site_nmae
    data["crps_kwh_1d"] = day.crps_kwh
    data["coverage80_pct_1d"] = day.coverage80
    data["levels"] = day.knots.astype(int)
    data.insert(0, "role", [P.ROLE_NAMES[P.MODELS[m][1]] for m in data.index])
    data.insert(0, "forecast", [P.MODELS[m][0] for m in data.index])
    csv = P.FIG / "table2_scores_data.csv"
    data.round(4).to_csv(csv, index=False)
    print("data ", csv)


if __name__ == "__main__":
    main()
