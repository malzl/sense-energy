# Figure redesign: notes for the paper

**Probabilistic Forecasting for Peak Demand Reduction**, 15 December 2026. This is the reply to
[FIGURE_BRIEF.md](FIGURE_BRIEF.md).

## What is returned

| Item | Where |
|---|---|
| The six vector PDFs with fonts embedded, under the original filenames | `proof/figures/` |
| PNG previews at 320 dpi | `proof/previews/` |
| Edited plotting code | `redraw/` (`figures.py`, `hospital_figure.py`, `contrasts.py`, `compatibility_figure.py`) |
| Proof with the current captions | `proof/main.pdf` |
| Proof with the proposed captions | `proof/main_with_caption_edits.pdf` |
| Proposed caption edits, sent separately as the brief asked | `caption_edits.tex` |

Run `python preview.py` from this folder to rebuild `proof/`.

The original manuscript, data, submission archives and other papers are unchanged.

## One rule changed the design: explanations belong in the caption

The plots contain data, axes with units, plain legends, facet names and panel letters. They
contain no notes, arrows, call-outs, brackets or value labels. Such annotations make a figure look
machine-made, and that is the reason for this rule. Every explanation such a label would carry is in
the caption.

Other rules for all six figures:
- Text has two sizes: 8 pt for labels and 7.5 pt for ticks and legends.
- All text is in ink. No text is in a series colour.
- Only the panel letters are bold.
- Colour always comes with a second cue (line style, marker or position).
- Markers have no white halo.

As a result, some requests in the brief are met in the caption rather than in the plot:

| Brief asked for | Now |
|---|---|
| Fig. 1a: labels "97 kW" and "90 kW" beside the threshold lines | A legend names both thresholds and their cuts |
| Fig. 1a: brackets with "1 h" and "4 h" | The outline on the time axis shows the length |
| Fig. 2a: labels "63%", "20%" and "42%" beside the marks | The dotted line at 10% links to panel b. The values are in the text |
| Fig. 2b: right-hand column "Full target (% of days)" | The six values are listed in the caption |
| Fig. 4: direction cue above each axis | The caption states which sign favours the nested forecast |
| Fig. 5b: the zero for nested forecasts drawn in the plot | The caption states it, as before |
| Fig. 6: direct labels | A legend. The 192-step comparison stays in the text |

If you want any of these labels back, each one is a few lines in the script.

## Figure by figure

### Figure 1
- **Panel a**
  - Two rows of cells below the profile share its time axis.
  - A filled cell is a half-hour above the threshold; the outline is the shortest window.
  - The 10:00 and 10:30 readings appear in both rows.
  - The gap from 11:30 to 12:30 stays empty inside the 4-hour outline.
  - Blue and dotted lines go with the 3 kW cut; orange and dashed lines with the 10 kW cut.
- **Panel b**
  - The columns are aligned, and both grids use one shading scale (90 light, 99 middle, 100 dark).
  - The values stay in the cells, because they are the data of the example.
  - Rows are in the order of `populations.csv`.
  - An orange outline marks the window chosen for a whole population. It is drawn outside the
    cells, so a cell (one reading) and an outline (one decision) cannot be confused.
  - The expected reductions are two small bar charts on one kW axis. In greyscale, the long dark bar
    swaps rows between A and B.

### Figure 2
- **Panel a:** dashed orange is the fixed window from 08:00 to noon; solid teal is the best four
  hours in hindsight. The tick "0+" keeps the strictly positive gap apart from a target of zero.
- **Panel b**
  - The outcomes use a blue ramp, so no colour has two meanings in the figure. Full is dark,
    partial middle, none light, and all three stay distinct in greyscale.
  - Extra space separates the four forecast rules from the two reference rows. All four forecast
    rules have the same weight.
  - Segments are `full`, `positive − full` and `100 − positive` from `ref == "history"`. They are
    rounded only for display.

### Appendix figures
- **Figure 3:** three panels share their axes. Each band has its own line style and marker: solid
  and circles for 0–5%, dashed and squares for 5–10%, dotted and triangles for 15–20%. All 12
  observations are kept, the observed quartiles are kept, and a light dotted line marks four hours.
- **Figure 4**
  - All 18 estimates are kept, with paired 95% intervals drawn with caps and a zero line.
  - The axis limits are computed from the interval ends, so every end is visible.
  - Units are in the axis labels and the caption.
  - The caption names the specialist for each panel.
- **Figure 5**
  - Spans are interval bars on one grid of periods, with periods 1–4 aligned across both bands.
  - Period 4 is shaded down both groups. The span that contains it is orange.
  - No lines join rows.
  - Ranges across the three fits are bars without caps, and the legend calls them "Range across
    three fits", so they cannot be read as the paired intervals of Figure 4.
- **Figure 6:** dense product is dashed orange with squares, the two cumulative sums solid teal with
  circles. The dense line stops at 192 steps. The figure shows medians with interquartile shading,
  on two log axes.

## Checks done
- `preview.py` passes:
  - all 13 CSVs agree with `reproduction.zip`;
  - fonts are embedded;
  - every figure is on its original page (1 on page 2, 2 on 7, 3 on 18, 4 on 19, 5 on 20, 6 on 23);
  - the proof has 25 pages;
  - the Impact Statement starts on page 8.
- With the proposed captions, the main text still ends on page 8, and there are no overfull boxes.
- The scripts assert the numbers the text quotes:
  - Fig. 1: 10:00–11:00 and 09:30–13:30, and 1.00 versus 3.25 kW;
  - Fig. 2: 63, 20 and 42%, and the rounded values 20, 25, 28, 28, 29 and 42;
  - Fig. 3: 85.0, 33.4, 82.2, 34.0, 89.4 and 69.1 at four hours;
  - Fig. 5: 7.1, 4.9 and 41.9%, then 3.1, 2.3 and 21.6%, and zero for nested forecasts;
  - Fig. 6: 162 and 5.0 ms.
- Figures 1 and 2 were checked at print size on their pages, in colour and in greyscale.
