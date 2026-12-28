# ICML 2027 scouting: aggregate answers and coherent paths

17 December 2026. Work for the machine-learning paper (not the Nature Communications data paper, and separate from the peak drafts in `results/papers/icml_peak_*`, which another agent maintains).

**Start with the paper-style draft:** `results/papers/icml_query_reconciliation/paper.md` (figures and their scripts next to it). Section 7 of the draft lists what is still missing.

## Layout

| Folder | Contents |
|---|---|
| `literature/` | Ten survey notes written by literature agents on 17 December 2026 (frontier models, adaptation, probabilistic and decision forecasting, energy, in-context theory, venue intelligence, classic canon, path baselines, healthcare operations, anatomy of landmark papers). Every entry is tagged by how it was verified; the shared web-search budget ran out part-way, so "not found" is weak evidence. |
| `tomography/cache/` | Chronos-3 per-step quantiles and aggregate (sum, max, min) quantiles for the hospital test year, sites and organisations (`code/scripts/icml_scout/tomo_infer.py`). |
| `tomography/*.parquet`, `*.csv` | Scores of every coupling, paired contrasts, the calibration audit, the synthetic recovery check, the battery decision, the identified-interval search. |
| `tomography/logs/` | Run logs and the printed reports. |
| `public/` | Windows of 31 public fev-bench tasks (`data/`), per-item path losses (`scores_base/`), ratios to Seasonal Naive (`ratios_base.csv`). |

Code: `code/scripts/icml_scout/`. Model runs use `/home/malzn/fm-envs/chronos3/bin/python` and one GPU; reports and figures use the project environment. The table in Appendix C of the draft maps every result to its script and output.

## Scope of the evidence

Chronos-3 Base with 8,192 steps of context throughout (a replication of the hospital comparison with Chronos-3 Large is in `tomography/logs/large_c8192.log`). Public results cover the 31 univariate, covariate-free tasks of fps-bench with up to 256 item-windows each and a re-implemented scorer. The AskTwice baseline is a re-implementation without the paper's calibration step.

## Later scouting: do forecasts use added information efficiently? (25 December 2026)

A processor-only pilot on the saved errors of the rolling seven-day benchmark. Chronos-3 uses the issued temperature efficiently one day ahead and moves too far seven days ahead, by the amount that the reliability of the control run predicts; the holiday flag is used efficiently at every lead. Scripts and method: `code/scripts/icml_scout/revision_pilot/` (README there). Aggregate outputs: `revision_pilot/`. The tomography direction above was stopped on 18 December (`results/papers/icml_literature_review/review.md`, `code/scripts/icml_path_pilots/RESULTS.md`).

## Public checks on fev-bench (25 December 2026)

`trust_screen/` holds three processor-only pilots with Chronos-2 on the official fev-bench windows, each with its rule in the script header (`code/scripts/icml_scout/trust_screen.py`, `plugin_pilot.py`, `asissued_pilot.py`). With exact inputs the model sizes its reaction about right on most covariate tasks; a self-made forecast of an input is worse than leaving the future blank and breaks the interval coverage; neither reliability weighting nor an as-issued input history beats leaving the future blank. `revision_pilot/input_map.txt` lists all inputs of the hospital benchmark on the same scale.

## Ceiling of a two-sided correction of forecast distributions (25 December 2026)

`correction_ceiling/` holds a check of the proposal in `results/reports/icml_forecast_uncertainty.md` (another session's brief), run with that study's own loaders and cached forecasts (`code/scripts/icml_scout/correction_ceiling.py`, needs the temporary caches named in `code/scripts/icml_routes/README.md`). With the median kept fixed and one positive factor for each side of the distribution, the best factors chosen in hindsight lower the loss by about 1 % in the median public task; factors learned on other tasks change it by about zero.
