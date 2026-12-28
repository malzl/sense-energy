# Figure sources

The master files [main.tex](draft/main.tex) and [supplements.tex](draft/supplements.tex) specify the panel order and captions. The [previous figure brief](archive/2026-12-15_editorial.zip) records the earlier design.

- **Figure 1e** is a schematic produced by [framework_e.py](framework_e.py). The three profiles illustrate peak timing and recharge. They are illustrative curves, with no site-level observations.
- **Figures 1a–d and 2–6** use panels from [the clinical forecasting figure code](../../../papers/clinical_forecasting/focused/figure_code/). Figure 4 shows the tree fitted once. The weather ensemble maps illustrate spread. Only the control enters the import forecasts.
- **Figure 7** uses [storage_figure.py](storage_figure.py). Draw the five panels from [cold-day profiles](draft/figures/storage_profile_data.csv), [the common start-time sweep](draft/figures/storage_start_data.csv) and [scheduling comparisons](draft/figures/storage_rules_data.csv). The optional refresh flag recalculates those aggregates from authorised study files. Positive differences in panel e mean a larger reduction from the daily Chronos schedule optimising expected kW after recharge.
- **Supplementary Figures 1–3** show meter coverage, weather dependence and spatial errors. **Supplementary Figure 4** collects the trust-level panels and accompanies the portfolio calculation.

Use the new scripts here for Figure 1e and Figure 7 when refreshing the artwork. Older plotting scripts refer to earlier figure numbers. The export script includes all 37 panels referenced by both documents.
