# Figure brief for the ICML paper

**Probabilistic Forecasting for Peak Demand Reduction**

Please redesign the six figures for [the current draft](main.pdf). Give Figures 1 and 2 most of your attention. You have latitude to change the visual design, panel arrangement and labels. Keep the scientific comparisons, numerical values, figure order and distinction between theory, public experiments and the SENSE application.

A reader should be able to explain from Figure 1 why a forecast can locate the peak perfectly and still recommend the wrong window. Figure 2 should show how often a better choice of start could help at hospitals and how often four hours would be too short even in hindsight.

## Start here

1. Unpack `figure_handoff.zip` into a fresh directory. If you already have the extracted package, work from its root. Read pages 1–8 and the captions of Figures 3–6. The current PDFs and PNGs are in `figures/` and `previews/`. The LaTeX files are in `icml2027_source.zip`.
2. Work in `redraw/`. This folder contains the plotting scripts, shared style and 13 input CSVs. The scripts use only synthetic examples and aggregate results. No hospital records, fitted models, downloads or new experiments are needed.
3. Run `python preview.py` from the extracted root. It builds all six figures in a temporary directory, compares the CSVs with the originals, embeds fonts, compiles a copy of the manuscript and writes `proof/main.pdf`, `proof/figures/` and `proof/previews/`. It requires Python with NumPy, pandas, Matplotlib and pypdf, plus Bash, Ghostscript, pdfLaTeX and BibTeX. The project Python environment already contains the packages.
4. Inspect the figures in the compiled paper at actual size, in colour and greyscale. The checks cannot tell whether a mark is aligned with the correct observation or whether a label obscures a line. Keep the original manuscript, data, submission archives and other papers untouched. The captions for Figures 3–6 are in `checks.tex` in the source archive. Send proposed caption edits separately.

## Main paper

### Figure 1 · The readings that determine a peak reduction

[Current figure](figures/windows.pdf) · Page 2 · `figures.py` · `introduction.tex`

**Panel a.** Keep the half-hour steps. The coloured dots currently overlap, which hides that two readings qualify for both targets. Try two rows of marks below the profile, aligned to the same time axis. Mark each qualifying half-hour and bracket the shortest continuous interval that contains all of them. The gap around midday must remain visible within the longer bracket. Label the two thresholds beside their horizontal lines.

| Target reduction | Readings that qualify | Shortest window | Duration |
|---|---|---|---|
| 3 kW | Above 97 kW | 10:00–11:00 | 1 hour |
| 10 kW | Above 90 kW | 09:30–13:30 | 4 hours |

The maximum is 100 kW. The 96 kW reading at 13:00 explains why the longer window must extend into the afternoon. Use the start and end of each half-hour for the brackets. Check the marks against `example.csv`, which uses a strict threshold.

**Panel b.** The two populations are a separate example with five periods. Align the columns and use one shared intensity scale. Keep all four equally likely rows in each population in the order in `populations.csv`. Both peak at 100 kW in period 3. Outline the preferred two-period window and place the expected reductions in a compact aligned comparison below the grids. Make the reversal easy to see in greyscale.

| Expected reduction for a 10 kW action | Population A | Population B |
|---|---:|---:|
| Periods 2–3 | 1.00 kW | **3.25 kW** |
| Periods 3–4 | **3.25 kW** | 1.00 kW |

The outlines indicate a decision for an entire population. Each cell represents a reading. Keep those two visual meanings distinct.

### Table 1 · Public benchmarks

The public experiments sit between the theory and the SENSE application. Keep Table 1 on page 6 as the numerical comparison. There is no need to duplicate it in another chart. If you have a proposal for a benchmark illustration, send it separately. The relevant comparison is 23.28% of capacity used for shuffled trajectories and 28.59% for intact history on ENTSO-E. The nested mixture gives 28.91%. The 5.31 percentage point difference measures the effect of shuffling.

### Figure 2 · Four hours of lower imports at acute hospitals

[Current figure](figures/hospital.pdf) · Page 7 · `hospital_figure.py` · `application.tex`

Keep SENSE in the application section. The example uses 3,043 observed daily profiles from 11 acute hospitals in seven NHS trusts. We average within each hospital and give hospitals equal weight. The reductions are simulated. Avoid any suggestion of observed energy savings, clinical feasibility or changes in emissions.

**Panel a.** Let a reader follow the fixed morning window from 63% of days with any reduction at all to 20% with the full target. Keep the point at `0+` distinct from a target of zero. At 10% of historical mean imports, show how the fixed start compares with the best four hours in hindsight. Place the 20% and 42% labels beside the corresponding marks, with enough space around the vertical guide. Derive label values from `hospital_gaps.csv`.

**Panel b.** Carry the same 10% target into this panel. Group the four forecast rules between two clearly separated reference rows. Retain the full, partial and zero outcomes on a common 0–100% axis. Try a right-aligned column headed “Full target (% of days)” to remove numbers from the short bar segments. Give history and the learned forecasts equal visual weight.

| Row, in display order | Full target (% of days) |
|---|---:|
| 08:00 to noon | 19.86 |
| Peak timing | 24.88 |
| History | 27.76 |
| Direct prediction | 28.24 |
| Nested spans | 28.78 |
| Hindsight | 42.32 |

Use `hospital_choices.csv` with `ref == "history"`. The three segments are `full`, `positive − full` and `100 − positive`. Round only after calculation. Keep whole percentages for display. The separate `fraction` column measures the amount of capacity used and belongs outside this chart. Direct prediction and nested spans each include history at equal weight. The forecast maximises expected reduction, which also values partial reductions.

## Appendix F

Keep the common dataset order of clinical sites, Portuguese electricity clients and database instances. These are the half-hourly panels. The native fev-bench tasks have different evaluation windows.

### Figure 3 · Duration required to cover high readings

[Current figure](figures/coverage.pdf) · Page 18 · `figures.py` · `duration_profiles.csv`

Use three aligned panels with common axes. Distinguish the bands 0–5%, 5–10% and 15–20% by line pattern or direct labels as well as colour. The current blue and teal lines are difficult to distinguish in greyscale. Keep the 12 half-hour observations. A light guide at four hours would connect this plot to Figure 2.

Lines give means across series and shading gives the middle 50% of series. A mean can lie outside this range. Preserve the observed quartiles. At four hours the lowest and highest bands give 85.0% and 33.4% for clinical sites, 82.2% and 34.0% for electricity clients, and 89.4% and 69.1% for database instances. The start is selected in hindsight.

### Figure 4 · Differences between forecasts

[Current figure](figures/comparisons.pdf) · Page 19 · `contrasts.py` · `contrasts.csv` and the three score files

Retain the three aligned dot plots, all 18 estimates, paired 95% intervals and a clear zero line. Each difference is the nested mixture minus the comparator. Add a short direction cue above each axis. Negative differences favour the nested forecast for duration CRPS and gap CRPS. Positive differences favour it for capacity used. Retain the signs.

Specify hours, percentage points of historical mean demand and percentage points of capacity respectively. The second comparator changes across panels. Name the duration, containment and direct prediction models in the key or proposed caption. Each is mixed equally with history. Allow all interval ends to remain visible. The database sample spans three time blocks.

### Figure 5 · Compatibility across bands

[Current figure](figures/compatibility.pdf) · Page 20 · `compatibility_figure.py` · three `*_compatibility.csv` files

In panel a, align periods 1–4 vertically across both bands. In the first band the two possible spans are [2, 2] and [4, 4]. In the second they are [1, 2] and [2, 3]. Each has probability one half in its band. Highlight period 4 down both groups so a reader can see why neither larger span contains it. Avoid connecting rows as if they were observed pairs.

In panel b, a day counts when at least one adjacent pair of bands has a minimum violation probability above 0.01. Use the `over1` column. Points give means and bars give ranges across three fits. Label that range explicitly to distinguish it from the paired intervals in Figure 4. Separate forecasts give 7.1%, 4.9% and 41.9%. With history they give 3.1%, 2.3% and 21.6%. Nested forecasts have zero violations by construction.

### Figure 6 · Computation time

[Current figure](figures/runtime.pdf) · Page 23 · `contrasts.py` · `complexity.csv`

Label the two series directly if space permits. The most useful shared comparison is at 192 steps, where the dense product takes 162 ms and the two cumulative sums take 5.0 ms. Stop the dense line there. Both axes are logarithmic. Preserve medians and interquartile ranges for 31 repeats, a batch of 16 profiles and a maximum length of one quarter of the horizon. The timings cover one forward sum. Use the supplied measurements.

## Style and delivery

- Use the shared settings in `figures.py`. The current palette uses ink `#142D3B`, blue `#156EAC`, teal `#087F79`, orange `#B5491F`, grey `#596776` and grid lines `#D7DFE3`. Use a consistent meaning for each colour within a comparison. Add line styles, shapes or labels where colour alone carries meaning.
- Keep a white background, aligned lowercase panel letters and concise sentence case labels. Aim for 8–9 pt labels at print size and strokes of at least 0.5 pt. Keep descriptive titles and full explanations in the LaTeX captions. Avoid decorative graphics, dark backgrounds, institutional identifiers and significance stars.
- Figures 1–5 occupy 6.75 inches of width. Figure 6 occupies 84% of that width. The current main figures are about 2.14 inches high. Preserve the eight-page main text and the unmodified ICML template. If a design needs more space, send an alternative separately.
- Return the six vector PDFs under the original filenames, high-resolution PNG previews, the edited plotting code and a compiled proof. Include short notes on substantive design changes and any proposed caption edits. Check the first two figures at print size, the direction and uncertainty labels in Figures 3–5, and the end of the main text on page 8. Leave the journal and ISF materials untouched.
