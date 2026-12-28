# Figure revision: hand-back to the manuscript editor

Reply to [FIGURE_BRIEF.md](FIGURE_BRIEF.md), 19 December 2026. The user asked that the captions be written by the research agent, so **no caption, label or prose in `main.tex` or `supplements.tex` was changed**. Section 3 below lists what each caption must now say.

## 1. What is returned

- **The 11 manuscript figures** in `figures/`: design, forward, gap_comparison, mix, issue_times_wide, sites, repeats, schedules, score_reuse, distance and readout. `issue_times.pdf` was regenerated as well. `learning.pdf` is unchanged, because the build does not draw it.
- **A rebuilt `main.pdf`** with the current captions.
- **Revised plotting code**:
  - `replication/figure_style.py` is new: one vocabulary for all figures, covering sizes, fonts, colours, the Figure 3 key and the marker sizes per pass.
  - `replication/visuals.py`
  - `replication/score_reuse.py`, function `plot` only
  - `replication/issue_times/issue_figure.py`, functions `plot_wide`, `cell_color` and the colour scale
- **A backup of the previous scripts, figures and PDF** in `../icml_forecast_audit_archive/before_figure_revision_20261219/`.

**Build check.** I ran the brief's command in a temporary copy.
- `make check` passed 62 tests and the table checks.
- The paper has 41 pages. The conclusion ends on page 8, the declarations start on page 9 and the appendices on page 11, as before.
- The last LaTeX log has no overfull boxes and no undefined references or citations.
- Every figure embeds its fonts.
- `main.tex` and `supplements.tex` were unchanged throughout, and were checked against their hashes before the copy.

## 2. Rules applied to every figure

1. **Each figure is drawn at its printed width**, so its type sizes are the printed sizes:
   - 6.75 in for the main figures and for Figures 7 and 8;
   - 0.93, 0.94 and 0.56 of that width for Figures 6, 9, 10 and 11, matching the `\includegraphics` widths in `supplements.tex`.

   Before this revision some figures were scaled up by as much as 26% in print (Figure 1), so their type differed from figure to figure.
2. **Two text sizes and one text colour.**
   - Sizes: 8 pt for axis labels and panel headings; 7.5 pt for ticks, legends and cell values.
   - Font: Liberation Sans, with Arial metrics.
   - All text is in ink. Only the panel letters are bold.
3. **The plots carry data, axes, legends, facet names and panel letters.** Notes, arrows, value labels, coloured text and white halos around markers are removed. Explanations and quoted numbers go in the captions. This is the user's standing rule for all project figures, and it takes precedence where the brief asked for text inside a plot (Section 4).
4. **Okabe-Ito colours with fixed meanings.**
   - Figures 1 and 2: vermillion is 16:30 and blue is midnight.
   - Figures 3 and 9 use the key from the brief: Chronos-Bolt Tiny issue time in blue circles, history length in teal squares, Chronos-2 at 10⁻⁶ in purple diamonds, Chronos-2 at 10⁻⁵ in orange triangles, low-rank adaptation as an ink cross.
   - The same blue circles mark the measured Chronos-Bolt issue-time gaps in Figures 4, 6 and 7.
   - Estimates with intervals are white diamonds on ink bars.
   - Every colour also has a second cue: a shape, a line style or a position.

## 3. Figure by figure: what changed and what the caption must now say

### Figure 1 · design
- **Panel a** is aligned on one time axis with ticks at 16:30, 00:00 and 24:00.
  - Both rows show the same history in grey: 336 readings over 7 days. The history is broken by a double slash and is **not to scale**.
  - The 15 readings between 16:30 and midnight are blue in the midnight row and empty in the 16:30 row.
  - The 48 target half hours are drawn to scale, at identical positions in both rows. Dotted guides mark their start and end.
- **Panel b** has two blocks.
  - **Fine-tuning**: rows "heads" and "tails" are the two equally likely assignments. Columns "day d" and "day d + 14" are two dates of one series. Each date receives one issue time.
  - **Evaluation**: both issue times are scored on both dates.
- **Caption must say:** the history is not drawn to scale; the two assignments are equally likely; the colours are 16:30 vermillion and midnight blue.

### Figure 2 · forward
- **Shared scale.** Both panels use the same x scale, from −50 to 46%, with the zero line in ink.
- **Rows.**
  - Dots on stems show the two randomly assigned groups. Vermillion marks dates trained with the first setting (16:30, or single readings). Blue marks dates trained with the second (midnight, or repeated readings).
  - White diamonds with 95% intervals show later dates.
  - Extra space and a thin rule separate later dates and the two datasets.
- **Headings and value labels.**
  - Panel b's heading reads "Repeat each reading: no new information".
  - The value labels are removed.
- **Values for the caption or text, after 16 passes:**

  | Panel | Dataset | First setting | Second setting | Later dates (95% interval) |
  |---|---|---|---|---|
  | a | SENSE | −21.3 | +27.8 | +11.6 (9.7 to 14.0) |
  | a | Portugal | −23.6 | +27.1 | +7.0 (4.9 to 9.7) |
  | b | SENSE | −43.6 | +33.6 | +0.2 (−3.1 to 2.7) |
  | b | Portugal | −33.4 | +40.5 | +9.0 (5.4 to 13.3) |

- **Caption must say:** which colour marks which group; that positive values mean lower CRPS (the axis reads "Reduction in CRPS (%)"); that only the later-date rows have intervals.

### Figure 3 · gap_comparison (central result)
- **All panels.** Axes use equal physical scales, so the diagonal is at 45°. The diagonal is dashed grey and labelled once in the shared legend as "exact agreement".
- **Panel a.**
  - The 20 equal-share observations are hollow grey markers in their own shape. They lie at a prediction of zero.
  - The 70 unequal-share observations are filled, with 85% opacity and no outlines.
  - All points stay at their actual coordinates, and the full range of −21 to 25 is kept.
- **Panels b and c** share the scale −1 to 13.4.
  - Lines join passes 1, 2, 4, 8 and 16 within one series.
  - Later passes have larger and more opaque markers, so the 16-pass point stands out.
- **The legend** has six entries: the four keys, "equal training shares" and "exact agreement".
- **Caption must say:**
  - the mean absolute error of the predicted gap: 1.2 percentage points against 4.4 for a prediction of zero, over the 70 unequal shares; 0.8 against 3.4 over the 40 comparisons in b and c;
  - what 70% means: the share of training forecasts issued at 16:30 for issue time, or supplied with two days of history for history length;
  - that hollow grey markers are equal shares, with a prediction of zero by construction;
  - that marker size grows with the pass count.

  These numbers were recomputed from `gap_comparison.load()` and give 1.207 / 4.426 and 0.770 / 3.387.

### Figure 4 · mix
- **Panels.** Figure 4 now has three panels:
  - **a** SENSE and **b** Portugal: the curve and the measured gaps as before.
  - **c** "Midnight update, 70% at 16:30": the two outcomes as data instead of text.
- **Panels a and b.**
  - The prediction is the ink curve. The measured gaps are blue circles with 95% intervals.
  - A light grey vertical band marks 70%.
  - The axis label is now "Training share at 16:30 (%)".
  - The gap scale is shared, with the zero line dashed.
- **Panel c** shows each dataset's reduction in CRPS from the midnight update, with 95% intervals:

  | Dataset | On training dates | Same dates held out |
  |---|---|---|
  | SENSE | −3.9% (−7.4 to −1.0) | +4.6% (1.9 to 7.9) |
  | Portugal | −7.2% (−13.3 to −3.2) | +5.1% (0.3 to 11.5) |

  The values come from `mix.csv`, columns `reused` and `withheld`, and their 14-day intervals. Their differences are the gaps at 70%: 8.5 and 12.3 points. The code asserts this.
- **Caption must say:**
  - negative values in c mean the update **raised** CRPS, so on training dates the hospital would keep 16:30;
  - c's two rows per dataset give the two benefits whose difference is the gap at 70% in a and b;
  - the band marks 70%.
- No panel letters of Figure 4 are referenced in the text. a and b keep their former meaning, and c is new.

### Figure 5 · issue_times_wide
- **Headings.** Dataset names sit above a thin rule. Each matrix has the heading "Relative to issue time" or "Relative to midnight".
- **Colour scale.** One sequential ink-blue scale runs from 0 to 4 scaled CRPS points. It stays monotone in greyscale, and the cell values are readable.
- **Diagonal.** Diagonal values are no longer bold: the colour already shows the diagonal in a and c.
- **16:30 row.** The 16:30 training row is outlined in panels a and b: 3.4, 2.5, 1.0 in a and 3.1, 3.0, 2.7 in b.
- **Below each matrix**, the means stay in two rows labelled "trained time" and "other times".
- **Caption must say:**
  - the colour scale covers 0 to 4 scaled CRPS points;
  - the outline marks the 16:30 training row in the two SENSE matrices;
  - input and output positions both change between the two layouts. Keep the brief's caution against causal language.

### Figure 6 · sites
- **Bars now show counts.** The axis of each panel ends at the number of series: 77 sites in SENSE and 80 customers in Portugal. The full grey bar is the denominator.
- **Labels.** Rows read "70% at 16:30" and "90% at 16:30". The axis label is "Series with a positive gap (count)".
- **Caption must change.** The current caption says the bars show "the percentage of sites". It should say they show **the number** of series with a positive gap out of all series:
  - 65 of 77 and 75 of 77 in SENSE;
  - 68 of 80 and 75 of 80 in Portugal.

  A positive gap is not a reversal.

### Figure 7 · repeats
- **Markers.** Predictions from the original assignments are open ink circles (4 per pass). Predictions from new assignments are open grey squares (3 per pass). The measured gaps in five groups are filled blue circles (4 per pass).
- **Layout.** The zero line is dashed and the passes are evenly spaced.
- **Caption must give** the marker key.

### Figure 8 · schedules
- **Markers and labels.** All estimates are white diamonds on ink 95% intervals, with a dashed zero line. Row labels are lower case, and the grouping is shown by spacing.
- **Kept from the brief.** The final row, the difference between the first two rows, is kept.

### Figure 9 · score_reuse
- **Key.** Symbols, sizes and lines follow Figure 3.
- **Low-rank adaptation** is a larger ink cross drawn on top, so it stays visible near the origin.
- **Axes.** Both panels share both axes. There is no fitted line or band.
- **Caption:** keep the correlations of 0.94 and 0.89 as descriptive. Say that crosses are low-rank adaptation after 1,000 updates.

### Figure 10 · distance
- **Annotations removed.** The arrow, the label "Area" and the formula are gone.
- **Content.** Only the excess above the cutoff is shaded. The cutoff is the dashed line, and the y axis has a tick at 103 instead of 100.
- **Caption must give** R_c(X) = Area / 712 = 1.09. The code asserts n = 712 and 1.09 from `scores.csv`.

### Figure 11 · readout
- **Markers.** Grey dots show the 18 fits per row. Short ink bars show the medians. The dashed line marks 50%. Row labels are lower case.
- **Caption:** no change needed.

## 4. Where the brief asked for text inside a plot

| Brief | Now |
|---|---|
| Fig. 3: report the mean absolute errors above the diagonal in a | Moved to the caption, as the brief also allows. |
| Fig. 3: label the diagonal "Exact agreement" in the plot | A legend entry, "exact agreement". |
| Fig. 4: an aligned comparison headed "Midnight update at 70% early forecasts" above each curve | Panel c shows the two outcomes as estimates with intervals, under the heading "Midnight update, 70% at 16:30". The words go in the caption. |
| Fig. 2: value labels such as −21.3%, +27.8% and +11.6% (shown in the old figure) | Removed. The values are in the table in Section 3. |
| Fig. 6: counts and denominators inside the bars | Counts are read on a count axis that ends at the denominator. Exact counts go in the caption. |
| Fig. 10: "Cutoff 103", "Area" and the formula with an arrow | A tick at 103. The formula goes in the caption. |

If you prefer any of these labels back, each is a few lines in the scripts.

## 5. Remaining concerns

- **Figure 4 is the only structural change.** The new panel c takes the place of in-plot text. If the editor prefers two panels, delete the third axis in `visuals.mix()`; the caption would then carry the four numbers.
- **The colours of Figure 2 panel b** mean "first setting" and "second setting" (single and repeated readings). They use the same colours as 16:30 and midnight in panel a, so the caption should say so in one clause.
- **Figure 6's caption is now wrong.** It still says "percentage" while the axis shows counts.
- **Greyscale.** It was checked only by design: shapes separate all categories, and the Figure 5 scale is monotone. Nobody has proofread a greyscale print.
- **Package files.** `overleaf.zip` and `replication.zip` were not rebuilt; packaging is left to the editor. `overleaf.zip` needs only the new figure PDFs. `replication.zip` also needs the new file `replication/figure_style.py`, because `visuals.py`, `score_reuse.py` and `issue_figure.py` import it.
