# Figure brief for the ICML paper

Please revise the figures in **Predicting How Forecast Comparisons Change When Training Dates Are Held Out**. Start with [the current PDF](main.pdf), particularly pages 1–8 and 33. Work in `results/papers/icml_forecast_audit/`. The latest draft has five main figures and six in the appendix. Keep this order, the current title and the eight-page main text.

## What the reader should understand

A hospital can use 15 more meter readings if it waits until midnight. A historical comparison can tell it to discard that update because the model has already seen those days at the earlier issue time. We want the reader to see how to recognise this problem, estimate its size from one randomised fit and reduce it during fine-tuning.

**Figure 3 is the central result.** Start there. Then make the decision visible in Figure 4 and explain why the preference weakens in Figure 5. Finish with Figures 1 and 2, then check the appendix for consistency. Retain figures that already do their job.

## The five main figures

### Figure 3 · How well does one fit predict the gap? · Page 5

Keep the three scatter plots in [gap_comparison.pdf](figures/gap_comparison.pdf). Make the diagonal legible and label it “Exact agreement” once. The horizontal axis is the predicted gap and the vertical axis is the measured gap, both in percentage points. Keep equal physical scales on both axes within each plot. Preserve negative values, the origin and all extremes.

- **a** shows all 90 comparisons. Distinguish the 20 equal-share observations with a light outline or neutral symbol. Their prediction is zero by construction. Keep the 70 unequal-share observations prominent. Use transparency and draw order to handle overlap. Keep the points at their actual coordinates.
- **b and c** show SENSE and Portugal on identical scales. Each has 20 observations at a 70% training share. Say what 70% means in the caption. It is the share of early forecasts or short histories. Connect only successive passes within the same dataset, model, setting and learning rate. Make the order 1, 2, 4, 8, 16 clear, with the final point easiest to find.
- Use the available space above the diagonal in **a** or the first caption sentence to report **mean absolute error of the predicted gap**. For the 70 unequal shares, one fit gave **1.2 percentage points** versus **4.4** for a prediction of zero. For the 40 observations in b and c together, the corresponding errors were **0.8** and **3.4**. Label the denominator wherever a number appears. Keep the second comparison in the caption if space is tight.
- Use a single shared legend. Match its colours and shapes in Figure 9. Low-rank adaptation belongs only in Figure 9 because those fits have no prediction from an equal-share fit.

### Figure 4 · Would the hospital wait? · Page 6

Keep [the curve and the measured gaps](figures/mix.pdf) at 10%, 30%, 50%, 70% and 90% early forecasts, with their 95% intervals. Give the 70% case a subtle vertical guide. Use the clear space above each curve for a short, aligned comparison headed **“Midnight update at 70% early forecasts”**. Express the two outcomes in ordinary language.

| Dataset | On training dates | Same dates held out | Measured gap |
|---|---|---|---|
| SENSE | 3.9% higher CRPS | 4.6% lower CRPS | 8.5 percentage points |
| Portugal | 7.2% higher CRPS | 5.1% lower CRPS | 12.3 percentage points |

The table is a numerical reference. Put just the first two outcomes in each plot, or in the caption if the text competes with the curve. Use the original Chronos-Bolt Tiny results after 16 passes from `mix.csv`, columns `reused` and `withheld`. These columns report **reductions** in CRPS, so a negative value means higher error. Derive the labels from the data.

A positive gap means the training dates understate the benefit of updating. A reversal requires opposite signs for the two benefits. Crossing zero on the gap axis does not establish a reversal. The 64.9% and 59.9% thresholds in Section 5.3 refer to the predicted benefit on training dates, a different quantity.

### Figure 5 · How much of the gain carries over to another issue time? · Page 7

Keep [the four matrices](figures/issue_times_wide.pdf) and their order. Use the headings **“Relative to issue time”** and **“Relative to midnight”** under each dataset name. Keep the same colour scale from 0 to 4 scaled CRPS points, with readable cell values. Label training time on the rows and evaluation time on the columns.

Guide the eye across the 16:30 training row in the two SENSE matrices. A fine rule or a slightly heavier row label is enough. At 16:30, 17:00 and 20:00 the gains are **3.4, 2.5, 1.0** in a and **3.1, 3.0, 2.7** in b. Preserve the midnight column and the two means below each matrix. Input and output positions both change in this comparison. Avoid claims that the experiment isolated the effect of shifting a reading or proved exactly what the model memorised.

### Figure 1 · What is randomised? · Page 2

In [design.pdf](figures/design.pdf), align the same 48 target half hours across the two forecasts. Show the common 336 readings, the 15 readings available only at midnight and the identical target day. Use a time break or state that the schematic is not to scale. In b, show two dates from one series, 14 days apart, with the two equally likely assignments. Make the distinction explicit in the graphic or caption. During fine-tuning each date receives one setting. At evaluation both forecasts are scored on both dates.

### Figure 2 · Why might the comparison mislead? · Page 2

Keep the two panels of [forward.pdf](figures/forward.pdf) and align the zero lines and scales. Give readers a direct cue that positive values mean lower CRPS. Separate the two randomly assigned groups from the later dates. Only the later-date rows have intervals in the source. Keep their whiskers visible, especially near zero in b.

Panel a uses **equal training shares**. On SENSE the reductions are −21.3%, +27.8% and +11.6%. These three numbers answer a different question from the 70% example in Figure 4. Panel b repeats each reading three times without supplying new information. Make that point explicit.

## Appendix and plotting code

Paths below are relative to [replication/](replication/). Figure names are the PDF filenames without the extension. Keep all existing LaTeX labels. The manuscript uses `issue_times_wide.pdf`. The alternative `issue_times.pdf` and the old `learning.pdf` are outside the manuscript.

| Figure | PDF | Plotting function | Data and checks |
|---|---|---|---|
| 1 | design | `visuals.py → design` | Section 3 and `pairs.py` and `allocation.py` |
| 2 | forward | `visuals.py → forward` | `tables/application.csv`, fixed inputs, 16 passes |
| 3 | gap_comparison | `visuals.py → gap_comparison` | `gap_comparison.py → load`, checked against `tables/gap_comparison.csv` |
| 4 | mix | `visuals.py → mix` | `tables/mix.csv` and `tables/application.csv`. Keep the existing reweighting formula and intervals. |
| 5 | issue_times_wide | `issue_times/issue_figure.py → plot_wide` | `issue_times/reproduce.py` from `issue_times/tables/balanced.csv` |
| 6 · p. 22 | sites | `visuals.py → sites` | `tables/site_counts.csv`. Show the counts and their denominators. These count positive gaps. A reversal requires a change in the preferred forecast. |
| 7 · p. 26 | repeats | `visuals.py → repeats` | `tables/study_seeds.csv` and `tables/study_repeat.csv`. Show all seven predictions and four measured gaps at each pass count per dataset. |
| 8 · p. 28 | schedules | `visuals.py → training_schedules` | `tables/vary_fold.csv`. Preserve the zero line, 95% intervals and the final difference between the first two rows. |
| 9 · p. 33 | score_reuse | `score_reuse.py → plot` | `tables/score_reuse.csv`. Keep 20 full fine-tuning points and one low-rank result per dataset. |
| 10 · p. 39 | distance | `visuals.py → walk` | `tables/example.csv` and `tables/scores.csv`. Shade only the excess above 103. Use the original area divided by 712, which gives 1.09. |
| 11 · p. 41 | readout | `visuals.py → strength` | `tables/scores.csv`. Show the 18 observations per row, the medians and the 50% reference. |

For **Figure 9**, make the low-rank crosses visible near the origin. Both axes use the same four scores. The correlations of 0.94 in SENSE and 0.89 in Portugal are descriptive. Keep both panels on the same scales. A fitted regression or a confidence band would suggest stronger evidence than the repeated measurements provide.

## Visual style and scope

- Optimise for the printed ICML page. Use vector PDFs with embedded fonts, a white background, sentence case, panel letters a–d, and a consistent type size near 8 pt after scaling. Avoid crowded legends and decorative elements. Inspect at final size and in greyscale.
- Use the existing Figure 3 key in Figures 3 and 9. Chronos-Bolt Tiny uses blue circles for issue time and teal squares for history length. Chronos-2 uses purple diamonds at 10⁻⁶ and orange triangles at 10⁻⁵. Low-rank adaptation uses a dark cross. Maintain consistent labels for SENSE, Portugal, 16:30 and midnight.
- Distinguish reductions in CRPS (%), differences between percentage reductions (percentage points) and absolute gains (scaled CRPS points). Compute from unrounded data. The matched schedules in Table 1 give gaps of 9.4 and 12.5 points with fixed inputs. They are separate from the 8.5 and 12.3 points in Figure 4.
- Keep the five main figures and Table 1 within eight pages. If space is tight, remove redundant labels and white space first. If a move is still necessary, propose Figure 4 for the appendix to the manuscript editor.
- Edit plotting code, figure PDFs and the corresponding captions in `main.tex` or `supplements.tex`. Preserve the surrounding prose, results, table data, model fits and ICML style files. Use the supplied aggregate tables only. No new experiments, external data, GPU work or changes to the journal manuscript.

## Rebuild and handoff

The following check runs from the repository root on the shared machine. It uses a temporary copy, regenerates the figures from the aggregate data and builds the paper. The local PEFT fallback belongs only in this workspace.

```bash
source .venv/bin/activate
cd results/papers/icml_forecast_audit
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d /tmp/icml-figure-check.XXXXXX)
export MPLCONFIGDIR="$work/mpl" AUDIT_OUTPUTS="$work/outputs"
unset AUDIT_TABLES AUDIT_FIGURES
cp -r main.tex supplements.tex references.bib Makefile *.sty *.bst replication "$work/"
mkdir "$work/figures"
if ! python -c "import peft" 2>/dev/null; then
    export PYTHONPATH="$HOME/.cache/uv/archive-v0/-fKtwjxqn24etNfC${PYTHONPATH:+:$PYTHONPATH}"
fi
nice -n 15 make -C "$work" paper PYTHON=python
```

Open `$work/main.pdf` and inspect the figure pages listed above. Check the last LaTeX log for unresolved references and overfull boxes. The current build passes 62 tests. The conclusion ends on page 8, the declarations start on page 9 and the appendices start on page 11.

Return the revised scripts, the 11 referenced PDFs in `figures/`, any necessary caption edits and a rebuilt `main.pdf`. Include a short summary of what changed, the page count and any remaining concerns. Leave archive packaging and publication to the manuscript editor. Keep the work local.
