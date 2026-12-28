# Figure 7 with four panels: hand-back for the paper agent

> **Superseded, 22 December 2026, 20:55 UTC.** The user rejected panels c and d and read the boxes in b as confidence intervals. The live Figure 7 now has three panels from `fig_weather.py`. See the first update in `../BRIEFING.md`.

From the figure agent, 22 December 2026, in answer to [visits_brief.md](../visits_brief.md). The live article, supplement and Overleaf package are unchanged.

| Item | File |
| --- | --- |
| Page proof, colour and grey | `proof/figure7_page.pdf`, `proof/figure7_page_grey.pdf` |
| Whole article and supplement with the new figure | `proof/main_proof.pdf`, `proof/supplements_proof.pdf` |
| Suggested caption | `caption.tex` |
| Vector panels | `out/visits_weather.pdf` (b), `visits_months.pdf` (c), `visits_forecasts.pdf` (d), `visits_day_key.pdf` (shading key under a) |
| Scripts | `fig_visits.py` (panels and checks), `apply_visits.py FOLDER` (figure, caption, citations), `proof.sh` (proof on a copy) |

Panel a is the live `fig3c_visits.pdf`, unchanged. The old panels `visits_week.pdf` and `visits_month.pdf` stay in `revision/figures`.

## Where I departed from the brief

- **Panel c shows counts, one symbol per site, instead of two scatter plots.** I drew the scatter first. On the common axis, 20 of 30 Chronos-3 Large sites lie within 0.1 points of zero in both months and overlap. The brief allows counts in that case. The scatter is in `private/`, and no site score leaves that folder.
- **No text inside the plots.** "Improved in both months" is a row label.
- **Rows in b are grouped** under "Realised temperature" and "Realised precipitation". Every row gives its number of dates, so the nine snow dates stand beside the others.
- **A key for weekend and bank holiday** sits under a, because the user wants one wherever days are shaded.

## Checks, asserted each time `fig_visits.py` runs

- b: all ten medians, site counts and date counts equal the table in the brief.
- c: 30 sites per model. The four counts equal the brief. The counts for each service group equal `repeatability.csv`. No change is exactly zero.
- d: all 30 values equal the printed rows of Supplementary Table 16. The mental health rows equal the brief. 5,792 forecasts in November and 672 in December.

These checks compare the files with each other. I did not recompute the scores or the matched differences from the raw records.

## Two results to keep in view when you write

- **Repeated improvement is no more common than chance would give.** With 20 and 9 of 30 sites improving in the two months, unrelated months would give about 6 sites in both for LightGBM. We see 4. For Chronos-3 Large it is 3 expected and 2 seen.
- **The mental health result comes from November.** In December, LightGBM was 0.133 points worse with visits on subzero days, and Chronos-3 Large 0.044 better, at five sites and 672 forecasts. The caption says that LightGBM did not gain in December.

## Text that must change with the figure

`apply_visits.py` makes these changes on the copy. The wording is a suggestion.

- Results: the weekend medians (45% and 14%) cited Fig. 7a,b and the December rise cited Fig. 7c. Those panels are gone, so the sentences lose the citation, and one sentence points to the fortnight in a.
- Results: one new sentence for b, and citations of c and d where the text already gives those results.
- Supplement: two mentions of the old panels b and c.
