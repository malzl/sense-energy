# Part three: weather scenarios

Start with PROTOCOL.md. Code: `code/scripts/hospital_extremes/`. Runs: `/dev/shm/sense-extremes-1018/runs` (lost at a reboot).

1. Weather: `fetch_nex.py`, `fetch_era5_box.py`, `climate.py`, `events.py`, `warming_maps.py`.
2. Runs: `run_scenarios.py` (CPU models), `gpu_queue.sh` (Chronos, card 0, shared lane).
3. Tables and figures: `finish.sh`. It can run at any time; models without finished runs are left out.

Tables here hold groups only. `private/` holds site values and never leaves this machine.

Changes after the protocol (23 December 2026):
- The expected change uses three slopes (below 12, 12 to 16, above 16 deg C). The first version set the middle one to zero.
- Record heat is defined on the same 24-hour windows as the forecasts, against all earlier windows since December 2022.
- Heat pump case: parameters of `analysis/estates.py` (48% of the heat does not depend on weather, from the gas meters of this project).

Report for the authors (23 December 2026): `report/report.pdf` (`report/build.py` builds it from `report.tex`, the panels in
`figures/out` and the preamble of the live article). Numbers in the text are typed by hand, Table 1 comes from
`scenario_changes.csv`. To update after new Chronos runs: `finish.sh`, then the text on irradiance and 4 deg C, then `build.py`.

Second part (27 December 2026; plan: PROTOCOL.md, fifth addition):

1. Weather with five variables: `fetch_nex_more.py`, `fetch_era5_more.py`, `rich_weather.py`.
2. Runs: `run_rich.py MODEL SCENARIO[:every]`, cards through `gpu_night.sh` (task files in `/dev/shm/sense-extremes-1018/night`).
3. Tables: `rich_results.py`, `emission_scenarios.py`, `place_contrasts.py` in `hospital_extremes/`.
4. Joint forecasts: `code/scripts/hospital_hierarchy/` (`nodes.py`, `forecast_nodes.py`, `fitted_nodes.py`, `reconcile.py`, `hierarchy_results.py`,
   `shared_errors.py`, `extreme_sums.py`, `extreme_left.py`; exploratory: `shift.py`, `more_history.py`). Tables in `hierarchy/`.
5. Clusters: `code/scripts/hospital_clusters/`, `clusters/SUMMARY.md`. Surroundings and kriging: `code/scripts/hospital_places/`, `places/SUMMARY.md`.
6. Figures `figures/night.py`, report `report/build_second.py` from `report/second_report.tex` (numbers are read from the tables).
7. Full distribution (28 December 2026): `daily_quantiles.py` (restore needs the login to the private archive), `score_later.py`, `full_distribution.py`,
   `north_cold.py`, `extrapolation.py`, `clinical_sites.py`, `clinical_heating.py`; sums of quantiles: `hospital_hierarchy/sum_quantiles.py`. Report text: `write_events.py`, `write_place.py`, `write_summary.py`, then `build_second.py`.
8. Main figure (28 December 2026): `main_figure_data.py` (maps, temperature densities, example week), `figures/main_figure.py` (panels `main_*`),
   caption in `report/main_figure.tex`, one-page proof `report/main_figure.pdf` from `report/build_main.py`. Not in the live article yet.
9. Left-out trusts (28 December 2026): `unseen_gpu.sh` (TimeXer fits and forecasts), `run_scenarios.py`/`run_rich.py` with `lightgbm_trust`, `lightgbm_all`, `timexer_trust`; `unseen_results.py`, `unseen_rich.py`.
10. 2030s and 2040s: `decades.py` (IPCC AR6 Figure SPM.8a, 12 climate models); rain and irradiance: `single_weather.py`, `rain_and_light.py`, `gpu_tasks.sh`.
11. Differences between sites and times of day: `heterogeneity.py`. Second figure with further results: same `main_figure.tex`.
12. Two-layer report (28 December 2026): `readings_only.py`, `spells.py`, `spell_results.py`, `tail_quality.py`, `often_and_size.py`, `group_transfer.py`, `group_transfer_check.py`
    and `code/scripts/estates/{eric_money,who_does_well}.py`; panels `figures/report_figures.py`; text `report/figure_report.tex` and `report/spells_text.tex`; `report/build_report.py`
    writes `report/figure_report.pdf`. Not in the live article (user: "no touching main yet").
13. Attribution and people at risk (28 December 2026): `past_climate.py`, `fetch_nex_early.py [winter]`, `attribution_forecast.py`, `likelihood.py [winter]`, `hospital_places/risk_map.py`; panels `a_*` and `r_*` in `figures/report_figures.py`.
14. City heat, old sites in bad condition, temperature within the day (28 December 2026, night): `hospital_places/urban_heat_fetch.py` (2 km air temperature, needs
    `OPENMETEO_API_KEY`; 1 km surface temperature) and `city_heat.py`; `estates/bad_condition.py`; `hospital_extremes/local_heat.py`, `temperature_paths.py`, `run_paths.py`
    (`SCRIPT=run_paths.py gpu_tasks.sh CARD ...`), `score_paths.py`, `city_models.py` (trained models fitted again with city temperature); panels `figures/city_figures.py`; text `report/city_text.tex`, `building_text.tex`.
15. Interventions, free grid capacity (corrected, see `INTERVENTIONS.md`) and SHAP (29 December 2026): protocol and outcome in `INTERVENTIONS.md`; `hospital_extremes/intervention_baseline.py weather|steps`, `intervention_cooling.py`, `shap_models.py predictors|inputs|collect`, `shap_reaction.py`; `estates/intervention_effects.py effects|overheating|capacity`, `intervention_checks.py links|room`, `shap_sites.py`; panels `figures/intervention_figures.py`; report `report/build_interventions.py` -> `interventions_report.pdf`. SHAP text, table and figure for the supplement: `report/shap_text.tex`, `shap_table.tex`, `shap_figure.tex` (not inserted in the article). Tables in `interventions/` and `shap/`.
16. Draft of the article with extremes, buildings and vulnerable people (29 December 2026): `hospital_extremes/resilience.py`, `hospital_places/vulnerability.py`
    (one building rank, within four types of site), panels `figures/article_figures.py [name ...]` (`art_x_*`, `art_v_*`), text `article_draft/sections.tex` and `methods.tex`.
    `article_draft/build_article.py` copies the live article, applies the new title, abstract and sections, and writes `article_draft/article_draft.pdf`. It only reads the live folder.
17. Shorter version of the draft and stronger baselines (29 December 2026): plan `article_short/BASELINES.md` (saved before any test score), `hospital_extremes/stronger_baselines.py`
    (LightGBM and kernel density, settings chosen on February and March 2025 only), `six_models.py` (extreme seasons with the chosen LightGBM), `hours_of_heat.py`,
    `hospital_places/home_areas.py`; panels `figures/short_figures.py`; text `article_short/part1.tex`, `part2.tex`, `part3.tex`, `supplement_more.tex`;
    `article_short/build_short.py` writes `article_short.pdf` and `supplements_short.pdf`. The live article and the longer draft stay as they are.
    Outcome: LightGBM 11.51 % (was 12.87) and kernel density 13.04 % (was 18.94) with meter readings; Chronos-3 Large (9.99 %) stays better at all 77 sites. The temperature
    forecast now helps LightGBM (-0.18 points), but much less than Chronos-3 Large (-0.62). Built documents: `article_short/article_short.pdf` and `supplements_short.pdf`.
