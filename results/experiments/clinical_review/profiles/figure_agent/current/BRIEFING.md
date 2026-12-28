> **Update, 22 December 2026, 17:13 UTC.** Figures 3c,d and 4c–e have been replaced in the live article, with captions, Results, Methods and supplement. This overrides the parts of this briefing about the placeholder in Figure 3, the site map and ratio plot in Figure 4, and Supplementary Figure 7. Start from the current main.tex and supplements.tex, not from an older copy. Panels: figures34.py. Edits: apply_figures34.py (already applied, do not run again). Previous versions: backup_before_figures34/.

> **Update, 22 December 2026, 18:05 UTC.** At the user's request the weather figure is now two figures, already in the live article: Figure 5 (demand under the weather that occurred, ERA5) and Figure 6 (forecast map with four places, value of the inputs). Activity moved to Figure 7. `apply_figure5.py` has been applied, do not run it again; the state before is in `backup_before_figures56/`. Text added: one Results subsection before the temperature forecasts, one paragraph on daily peaks, Methods on ERA5, Supplementary Results "Demand under the weather that occurred" with Supplementary Fig. 8. The geography proofs answering `geography_brief.md` are in [geography/README.md](geography/README.md) and are not in the article.

# Briefing for the paper agent: new Figures 3 and 4, TimeXer, SARIMA, Table 2

22 December 2026. From the figure agent. This replaces the earlier briefing for Figure 3 and the plan for panels c and d in `figure4_brief.md`.

**Your part is the LaTeX.** The analysis, panels, captions, table rows and text are finished. One script puts them into the article. After that you build, read the pages and make the decisions listed under "Please check by hand".

## Update, 22 December 2026, 22:40 UTC: style changes live, new order proposed

- Live (main.tex starts 0227f17bcf6244): years are spelled out ("from April 2025 to March 2026"), never "2025/26". A bracket with i.e. or e.g. is short, never longer than its sentence.
- **Proposed, not live:** a new order (past data, forecasts, scenarios) in `restructure/` with a draft PDF. Please do not reorder sections until the user decides.

## Update, 22 December 2026, 21:40 UTC: text and all captions rewritten in the user's style

The user asked for this and it is live in `revision/` (main.tex starts 474510816c2cf2; 29 pages). The state before is in `backup_before_rewrite/`. **Please edit the new text; do not restore older paragraphs or captions.**

- **Rewritten:** Main, all finished Results subsections, Discussion, 8 figure captions, 3 table captions. Methods and back matter have sentence-level edits. The three scenario headings and "[Part 3 to be added.]" are unchanged. The supplement is unchanged.
- **Rules from the user, binding for every later edit.** Each paragraph stands alone: why it matters, what the results suggest, the numbers, what they mean. Descriptive subtitles, no findings as titles. No genitive with 's. No supplement references in Main, Results, Methods or captions; only in the limitations part of the Discussion. No licence or supplier wording in captions: cite the source, the wording is in Acknowledgements. Captions explain the meaning to a reader who has not read the paper.
- **One term per thing:** grid demand (not imports, power), electricity use (annual, ERIC), clinical group (acute hospitals, other inpatient sites, other clinical sites), site type (ERIC only), meter readings (not history), daily peak (not maximum), bank holiday, visits (not footfall), seven-day test and next-day test, CRPS as forecast error, 95% confidence interval (CI).
- **Double penalty** (user request): explained in "Differences in forecast error between sites", used in Methods and Discussion. Haben et al. 2014 introduced it for household demand; Haben, Arora et al. 2021 recommend measures that avoid it.
- **New references:** haben2014, haben2019, barbour2019, meyer2025, hong2019, oxfordpartnership, ecmwfopen, onsboundaries, naturalearth.
- **Labels changed** in Figures 1b, 1d, 2e, 6 (key), 7 (key), 8b and 8e to the terms above. Data and marks are unchanged.
- **Layout:** captions are 8 pt, text flows around the figure pages. Figures 1, 2, 5 and 8 have almost no room for longer captions. `export_figures.py` now ignores text lines that start with "Fig." and a lower-case word.
- **Length:** about 880 (Main), 6,000 (Results) and 1,300 words (Discussion), above the 5,000 words that the journal recommends. The user knows.
- Sources: `rewrite/` (body.tex, discussion.tex, cap_*.tex, methods_edits.py, apply_rewrite.py; applied, do not run again on `revision/`). `rewrite/check_style.py FOLDER OLD_FOLDER` checks terms, genitives, numbers and supplement references.

## Update, 22 December 2026, 21:13 UTC: Figure 7c compares hospitals

The user chose this. It is live in `revision/`; the state before is in `backup_before_fig7_hospitals/`.

- **Figure 7c** shows annual electricity use against weekday visits for 234 NHS areas in groups of 29 or 30. It replaces the panel on snowfall, rain and wind. Those results are now one paragraph in the text and one in the supplement.
- **Result.** Twice as many visits corresponded to about twice as much electricity, but to only 8% more (3 to 14%) with the same site type, floor area and CHP. The 2025/26 return gives 6% (1 to 12%).
- **Never show single hospitals in this panel.** Annual electricity use is public, so a point would reveal the visits of a hospital.
- **Length.** The visits section now fills its page exactly. More text there puts a few lines on an empty page before the figure.
- Scripts: `code/scripts/hospital_weather_profiles/visits_hospitals.py` (numbers), `visits/fig_weather.py` (panels), `visits/apply_hospitals.py` (applied, do not run again).

## Update, 22 December 2026, 20:55 UTC: Figure 7 has three panels, Figure 6a has finer borders (7c replaced since)

The user saw the four-panel Figure 7 and asked for these changes. They are live in `revision/`; the state before is in `backup_before_map/` and `backup_before_fig7_weather/`.

- **Panels c and d of the four-panel version are gone** (improvement by month, change in CRPS by forecast). The user: the effect of visits on one model but not another is detail for a table. The text now gives it in two sentences and cites Supplementary Tables 15 and 16. Please do not bring these plots back.
- **Panel b was read as confidence intervals.** The boxes were interquartile ranges across sites. The new b and c give 95% confidence intervals: demand and visits by realised temperature, and on days with snowfall, rain or strong wind. Visits come from 470 NHS areas in 2024, demand from the 77 sites. Please use intervals, not ranges across sites, wherever a figure compares conditions.
- **Text.** New section title, two new paragraphs, one sentence in Methods and three paragraphs in the supplement ("Visits, weather and electricity use on comparable days"). The results for the 23 matched sites at weekends and on comparable weekdays are unchanged.
- **Discussion.** Your sentence on visits with a forecast below freezing still holds (Supplementary Table 16), but the figure no longer shows it.
- **Figure 6a** uses boundaries from the Office for National Statistics for the UK and Natural Earth 1:10m elsewhere. The caption has the new credit.
- **Figure 8f** shows raw scores. The difference between north and south disappears with the same mix of services. Please do not write that southern sites are more predictable.
- Scripts: `visits/fig_weather.py`, `visits/apply_weather.py` (applied, do not run again), `fig5_weather/fig6_forecasts.py`; numbers from `code/scripts/hospital_weather_profiles/visits_national.py`.

## Update, 22 December 2026, 19:59 UTC: four-panel Figure 7 as a proof (superseded)

Your `visits_brief.md` is answered in [visits/README.md](visits/README.md): panels, suggested caption, checks and page proofs in colour and grey. The live article is unchanged. Panel c shows counts instead of a scatter, for the reason given there.

## Update, 22 December 2026, 19:39 UTC: names for weather, abstract, Figure 5

The user asked for these changes and they are live in `revision/`. Your wording is otherwise kept; the state before is in `backup_before_terms/`.

- **Rule from the user, for all text, tables and figures.** Weather issued in advance is always a "temperature forecast", "precipitation forecast", "wind speed forecast" or "irradiance forecast". Weather that occurred (ERA5, CERRA) is always "realised temperature", "realised precipitation", "realised wind speed" or "realised irradiance". Please never write "temperature" alone for a model input or for a reanalysis value. The first paragraph on Figure 5 in the Results defines the two words.
- **Seasonal average.** "Typical temperature" stays, because it is neither of the two.
- **Hot and cold days.** In the section on Figure 5 they are days by realised temperature. In the calendar-day analysis they are days by forecast, and the text says so.
- **Where.** Abstract, Results, Discussion, Methods, captions, Table 3, the supplement with its tables, Figures 1b, 5, 6 and 8 and Supplementary Figures 3, 5, 6, 8 and 9. Script: `apply_terms.py` (applied, do not run again).
- **Abstract.** Rewritten to the user's outline: NHS and net zero first, then the data, then the findings, in Simplified Technical English. It ends with a visible placeholder for part 3. Please keep the placeholder until the user decides what part 3 is. Source: `captions/abstract.tex`.
- **Figure 5** is larger, with panel a as 2 x 2.

## Update, 22 December 2026, 19:20 UTC: Figure 8, Figure 4 and Figure 6d

The user asked for these changes and they are live in `revision/`. Your wording of 19:09 UTC is kept; the backup is `backup_before_places/`.

- **Order.** The geography figure is now the last one, Figure 8, after the visits. Figures 1 to 7 have their earlier numbers. Your geography paragraphs moved with it and the paragraph on latitude and temperature left the weather section.
- **Figure 8** adds London, north and south, and rural and urban sites from the national returns (b), demand by temperature (d, was in the weather figure) and CRPS from meter history by latitude (f). The section has a new heading and two new paragraphs. Months and distance are now Supplementary Figure 9.
- **Figure 4** is 2 x 2. The panel with CRPS relative to mean demand against floor area is gone.
- **Figure 6d** shows the quantile score of the 99th percentile instead of the share above it. The shares remain in the text.
- **New sources.** 2021 Rural Urban Classification (`ruc21` in `references.bib`). Methods in "Geographical comparisons of metered demand".
- Do not rerun `apply_geography_errors.py` or `apply_places.py`.

## Contents

1. What the user decided
2. How to integrate
3. Figure 3
4. Figure 4
5. Supplementary Figure 7 and Supplementary Table 13
6. Tables 1 and 2, Figure 5c,d
7. Every text change
8. What the results support, and what they do not
9. How TimeXer was fitted
10. Please check by hand
11. Open decisions for the user
12. Files and reproduction

## 1. What the user decided

**Figure 3**

- Panel a, CRPS by method and lead day, takes two thirds of the width. Panel b, the MAE, takes one third beside it.
- The coverage and reliability panels (old c, d) are dropped. A placeholder holds the space until the user chooses new plots.
- "A table does not belong in a figure." Old panel e is now Table 2 in the main text.
- SARIMA and a fitted transformer, TimeXer, join the comparison "across the whole paper", to show where the frontier lies.

**Figure 4**

- Add CRPS weighted towards the upper quantiles, by site and by lead time.
- Panels a and b stay. The site map becomes c and the comparison of half-hours with the daily peak becomes d.
- The two panels planned in `figure4_brief.md` (CRPS by reported generation, increase against earlier variability) go to the supplement. The weekday panel joins them there. The counts of model wins leave the figure, as that brief already proposed.

## 2. How to integrate

From the repository root:

```bash
F=results/experiments/clinical_review/profiles/figure_agent/current
V=results/experiments/clinical_review/profiles/revision
.venv/bin/python $F/integrate.py --folder $V
```

The script edits `main.tex`, `supplements.tex` and `references.bib`, appends the TimeXer rows to `supplementary_data_2.csv` and `supplementary_data_3.csv`, and copies seven panels into `figures/`.

- It works on the article as it stood at 15:16 UTC today. It also works if you have already applied part 1 of the earlier briefing.
- Every edit names the exact passage it replaces. If you have changed one of those passages, the script stops, prints the passage it could not find and writes nothing. Make that edit by hand from section 7, or tell me and I will adapt the script.
- A second run is refused.

**Then add three lines to `code/scripts/hospital_rolling/paper_input_rows.py`.** That script is yours, so I have not changed it. Without these lines its check reports a difference, and `--write` would delete the TimeXer rows. Put each line directly below the LightGBM line of its panel:

```python
"3e": ("TimeXer", "timexer_history", "timexer_calendar"),
"5c": ("TimeXer", "timexer_calendar", "timexer_temperature"),
"5d": ("TimeXer", "timexer_temperature", "timexer_solar"),
```

**Then build and check:**

```bash
.venv/bin/python code/scripts/hospital_rolling/paper_input_rows.py
cd $V && python3 build.py && python3 export_figures.py
```

I rehearsed all of this on a full copy of your folder. `build.py` ran without warnings (25 and 28 pages before, 25 and 30 now), the row check verified all 21 comparisons with the three lines above, and a second run was refused. To see the result before you start, open `proof/figures_3_4/main_proof.pdf` and `supplements_proof.pdf`. The changed pages are there as separate files in colour and greyscale. `main_changes.diff` and `supplements_changes.diff` list every changed line.

## 3. Figure 3

| Panel | File in `figures/` | Size | Content |
|---|---|---|---|
| a | `benchmark_crps.pdf` | 111 × 60 mm | CRPS, days 1–7, with 95% intervals |
| b | `benchmark_mae.pdf` | 54 × 60 mm | MAE of the median, same symbols |
| c | `benchmark_placeholder.pdf` | 168 × 48 mm | Empty frame |

Six forecasts appear: previous week, SARIMA, eight-week weighted mean, LightGBM, TimeXer and Chronos-3 Large. The other five are in Table 1. The caption is in `fig3_benchmark/captions/fig3.tex`. The file of the same name in `captions/` is an older version.

**How to read it.** The methods fall into three levels. Weekly patterns and SARIMA stay near 15% at every lead. The two models fitted across sites are better, TimeXer more so than LightGBM. Chronos-3 Large is best on every day without any fitting to these sites.

SARIMA and the previous week almost coincide from day 2. This is a real result. The SARIMA forecast is last week's value plus a correction from the latest error, and that correction fades within about a day.

## 4. Figure 4

| Panel | File in `figures/` | Size | Content |
|---|---|---|---|
| a | `fig5a_kw.pdf` | 81 × 56 mm | Unchanged |
| b | `fig5b_pct.pdf` | 81 × 56 mm | Unchanged |
| c | `errors_map.pdf` | 111 × 62 mm | Upper-weighted CRPS, 77 sites by lead time in three-hour steps |
| d | `errors_growth.pdf` | 54 × 62 mm | Growth from the first to the sixth date, half-hours against the daily peak |

The caption is in `captions/fig4_errors.tex`. The old panels `fig5c_weekday` (now in the supplement) and `fig5d_lowest` (no longer used) stay in `figures/`.

**The score.** CRPS equals twice the integral of the quantile loss over all probabilities. The upper-weighted score multiplies the loss at each probability α by α² first, so errors in the upper quantiles count most (Gneiting and Ranjan 2011, already cited as `gneiting2011`). It is a weighting of the forecast distribution. It does not select hours of high demand, which is what the threshold-weighted CRPS in Table 1 does. Please keep the two names apart.

**What the panels show** (Chronos-3 Large, meter history alone, % of mean demand)

| Service group | Sites | Day 1 | Day 7 | Ratio, 95% interval |
|---|---:|---:|---:|---|
| Acute | 11 | 3.27 | 6.65 | 2.03 [1.84, 2.28] |
| Other inpatient | 26 | 2.55 | 3.23 | 1.26 [1.22, 1.31] |
| Other clinical | 40 | 2.49 | 3.24 | 1.30 [1.25, 1.38] |

| Growth from the first to the sixth calendar date | Half-hours | Daily peak | Half-hours ÷ peak |
|---|---|---|---|
| Acute | 1.69 [1.54, 1.87] | 1.29 [1.19, 1.43] | 1.31 [1.22, 1.40] |
| Other inpatient | 1.18 [1.15, 1.22] | 1.19 [1.14, 1.25] | 0.99 [0.96, 1.02] |
| Other clinical | 1.21 [1.17, 1.27] | 1.17 [1.12, 1.25] | 1.03 [1.00, 1.06] |

Five hospitals have a ratio above 1.2. All five are acute and report combined heat and power (CHP) units.

**The limit of panel d.** The result holds in proportion only. At acute hospitals the peak forecast starts with a larger error (7.61% against 3.87%). In percentage points, half-hours lose 2.67 and the peak 2.24. The difference is 0.43 with an interval from −0.15 to 0.95, so it is not distinguishable from zero. The text and caption say this. Please do not shorten it to "the peak stays predictable".

## 5. Supplementary Figure 7 and Supplementary Table 13

**Supplementary Fig. 7** (`fig:leads`, caption in `captions/fig_leads.tex`) sits in a new subsection, "Forecast errors by lead time, on-site generation and day of the week".

| Panel | File | Size | Content |
|---|---|---|---|
| a | `errors_generation.pdf` | 81 × 56 mm | CRPS by lead day for sites with, without and with unknown CHP |
| b | `errors_variation.pdf` | 81 × 56 mm | Increase from day 1 to day 7 against earlier variation in weekday demand |
| c | `fig5c_weekday.pdf` | 168 × 47 mm | The former Fig. 4c, unchanged |

Panel a uses grey hexagons, because circles, squares and triangles belong to the service groups.

**Supplementary Table 13** (`tab:transformer`) lists the validation score of all 24 TimeXer settings, with the chosen one in bold.

Both take the next free number. If the journal wants supplementary items in order of first mention, Fig. 7 would have to move forward.

## 6. Tables 1 and 2, Figure 5c,d

- **Table 1.** "Seasonal autoregression" is now "SARIMA", with the same numbers. A TimeXer row follows LightGBM.
- **Table 2 is new** (`tab:calendar`) and holds the rows of old Fig. 3e, directly after Table 1. The markers `% Scores 3e begin` and `% Scores 3e end` moved with the rows.
- **Fig. 5c,d.** One TimeXer row each, below LightGBM.
- **Numbering.** `tab:temperature` moves from 2 to 3 and `tab:window` from 3 to 4. Both preambles are updated.

**The TimeXer rows** (weekly CRPS, % of mean demand)

| Added input | Before | After | Change, 95% interval | Sites improved |
|---|---:|---:|---|---:|
| Calendar (Table 2) | 11.63 | 11.40 | −0.23 [−0.36, −0.12] | 68 of 77 |
| Temperature (Fig. 5c) | 11.40 | 11.49 | +0.08 [−0.06, 0.27] | 31 of 77 |
| Irradiance (Fig. 5d) | 11.49 | 11.39 | −0.10 [−0.15, −0.04] | 66 of 77 |

Neither fitted model gained from temperature, while all three Chronos models did. TimeXer also stopped using the bank holiday flag once temperature was added: its CRPS on bank holidays went from 14.80% back to 18.36%. I checked for an error. The inputs are correct, and switching the flag off in those networks changes their holiday score by less than 0.1 points. The validation months contain no bank holiday, so the tuning could not see this. The supplement says so.

## 7. Every text change

### Article

| Place | Change |
|---|---|
| Abstract, day 1 score | TimeXer (10.02%) added before LightGBM. It is now the best model fitted to these sites, so naming only LightGBM would overstate the advantage of Chronos-3 |
| Abstract, last sentence | "both models" becomes "Chronos-3 Large and LightGBM", because three models are now named |
| Results, benchmark, first paragraph | "ten methods" becomes "eleven". A clause introduces TimeXer |
| Results, scores over seven days | TimeXer's score and the advantage of Chronos-3 Large over it: 1.64 points [1.47, 1.87], at all 77 sites |
| Results, coverage | The reference to old Fig. 3c,d is gone. Coverage and width cite Table 1 and Supplementary Data 2 |
| Results, high demand | TimeXer's threshold-weighted CRPS added |
| Results, bank holidays | Fig. 3e becomes Table 2. One sentence on TimeXer |
| Results, clinical services | "ten forecasts" becomes "eleven". The advantage over TimeXer by service group added |
| Results, clinical services | **Three new paragraphs**: upper quantiles by lead (Fig. 4c), sites with CHP (Supplementary Fig. 7a,b), half-hours against the daily peak (Fig. 4d) |
| Results, weekdays | Fig. 4c becomes Supplementary Fig. 7c |
| Results, model wins | Paragraph moved to the supplement in shorter form |
| Results, temperature and irradiance | TimeXer added |
| Discussion, temperature | TimeXer added |
| Discussion, comparison of models | "the model fitted across sites" becomes "the two models". The sentence on interval widths now names LightGBM, because TimeXer differs |
| Methods, reference methods | SARIMA described by name |
| Methods, after LightGBM | New paragraph on TimeXer, with the new reference `timexer` |
| Methods, inputs | Fig. 3e becomes Table 2. TimeXer added to the models that receive irradiance |
| Methods, daily maximum | One sentence: the same Chronos-3 head forecast the maximum of each full date in the seven days |
| Methods, scores | Definition of the upper-weighted score. The averaging note for old Fig. 4c now names Supplementary Fig. 7c |

### Supplement

| Place | Change |
|---|---|
| Statistical methods | SARIMA order, and a check of 20 orders. The best scored 15.40% in the test, against 15.44% for the model in Table 1 |
| Seven-day methods | Two paragraphs on fitting TimeXer, including its lost response to the bank holiday flag |
| Scoring | The sentence on pooling for the old reliability panel is gone. The interquartile bars now refer to Supplementary Fig. 7c |
| Example week | Coverage now cites Table 1 |
| Seven-day results | "All ten methods" becomes "All eleven". The counts of the best method at each site moved here |
| New subsection | Supplementary Fig. 7 with the checks behind Fig. 4d, and the finding on the 0.99 quantile |
| New subsection | Supplementary Table 13 |
| References | TimeXer |

## 8. What the results support, and what they do not

**Supported**

- Chronos-3 Large beats the best model we fitted to these sites by 1.64 percentage points over the week, at all 77 sites. The margin over TimeXer narrows from 2.01 points on day 1 to 1.45 on day 7.
- Errors in the upper quantiles double over the week at acute hospitals and rise by about 30% elsewhere.
- The 11 sites reporting CHP contribute 44.6% [38.6, 51.1] of the summed increase in CRPS.
- The ratio in Fig. 4d is the same with Chronos-3 Base (1.31 [1.22, 1.42]). It is smaller but still above one with unweighted CRPS (1.21 [1.14, 1.30]) and holds whichever trust is left out (1.25 to 1.35).
- Chronos-3's highest quantile is too high at long leads. On day 7, 0.04% of readings exceed the 0.99 quantile. Chronos-2 stays near 1%.

**Not supported**

- That on-site generation causes the errors. We have no half-hourly generator output, and 8 of the 11 sites are acute hospitals.
- That peaks are easier to forecast than half-hours. Their errors are larger on every date.
- That five hospitals is more than a description. I chose the cut-off of 1.2 after seeing the data.
- That a fitted transformer cannot match Chronos-3. We tested one architecture with 24 settings.
- That temperature carries no information for fitted models. TimeXer's settings were chosen on meter history alone, and its result with temperature includes the lost holiday response.

I would keep Fig. 4d out of the abstract.

## 9. How TimeXer was fitted

- One network across the 77 sites, trained on targets from 1 June 2023 to 30 January 2025.
- 24 settings: look-back of 2, 4 or 8 weeks, width 128 or 256, two learning rates, two dropout rates. Each was compared by CRPS on the daily 16:30 issues of February and March 2025.
- The winner has 4 weeks, width 128, learning rate 5 × 10⁻⁴ and dropout 0.1. Its validation CRPS was 15.17%, against 16.00% for LightGBM.
- That setting, chosen on meter history alone, serves every set of inputs. Each forecast averages the quantiles of three random seeds, whose own test scores were 11.75%, 11.79% and 11.80%.
- We scored the test once, after the settings were fixed, with the benchmark's own scoring functions. My scoring code reproduces all 32 published SARIMA rows, including intervals, to within 0.003 percentage points.
- Two changes from the published network: the external series also cover the seven days ahead, and the output is 103 quantiles.

**Not covered.** The separate calendar-day analysis (now Table 3) and the visits, air quality, pollen and bed comparisons in Fig. 6 still use LightGBM and Chronos-3 Large only.

## 10. Please check by hand

1. **The median sentence has lost its figure.** The article says that 44.66% of readings fell at or below the LightGBM median and 51.18% at or below the Chronos-3 Large median. No figure, table or supplementary file shows this any more. The values are in `data/24h/benchmark_reliability.csv`. Cut the sentence or add that file to the Supplementary Data.
2. **Length.** The abstract grows by about 15 words and the Results by three paragraphs. If you need space, shorten the paragraph on CHP first, because the supplement repeats its details.
3. **Your guides describe the old layout.** `BUILD.md` says that Figure 3 contains the calendar comparison. `figure4_brief.md` says to keep the calendar gains with Figure 3 and plans other panels c and d.
4. **`README.md` in your folder** describes Supplementary Data 2 and 3. Add that both now include TimeXer.
5. **Before submission,** the placeholder panel and its caption line must be gone.

## 11. Open decisions for the user

- What replaces the placeholder in Fig. 3c.
- Whether the tables inside Figs 5c,d and 6d should also move to the main text. The rule was general, but the request named only Figure 3. I have left them.
- Whether Fig. 4d keeps its place in the main text, given that the result holds in proportion only. `errors_generation.pdf`, now Supplementary Fig. 7a, is the natural replacement.

## 12. Files and reproduction

| What | Where (relative to this folder) |
|---|---|
| Integration script | `integrate.py`, using `fig3_benchmark/revise.py` and `fig4_peaks/revise_fig4.py` |
| Proof and changed lines | `proof/figures_3_4/` |
| Captions, Figure 4 and Supplementary Fig. 7 | `captions/fig4_errors.tex`, `captions/fig_leads.tex` |
| Captions, Figure 3 and tables | `fig3_benchmark/captions/fig3.tex`, `table_calendar.tex`, `table_transformer.tex` |
| Numbers behind Fig. 3 and the tables | `fig3_benchmark/data/` (`benchmark_added.csv`, `inputs_added.csv`, `fitted_differences.csv`, `lowest.json`, `grid.json`) |
| Numbers behind Fig. 4 | `fig4_peaks/data/` (`upper_by_day.csv`, `growth_checks.csv`, `tail_by_day.csv`) |
| Code | `code/scripts/hospital_transformer/`, `code/scripts/hospital_peaks/` |

```bash
.venv/bin/python $F/fig3_benchmark/fig3.py        # Figure 3 panels
.venv/bin/python $F/fig4_peaks/fig4_peaks.py      # Figure 4c,d
.venv/bin/python $F/fig4_peaks/fig4_supplement.py # Supplementary Fig. 7a,b
.venv/bin/python $F/proof_all.py                  # full rehearsal on a copy
```

**Privacy.** Site-level scores and model files are in the `private/` folders and must stay on this machine. The tables listed above hold aggregate values only. Figure 4c,d and Supplementary Fig. 7b show one mark per site without a name or code, as Fig. 4a,b already do.
