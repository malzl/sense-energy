# Updated mobility archive rerun
26 November 2026. Local SENSE research checkout. Read both ZIP inventories. Validated all five repeated MVP tables against the prior CSVs. The new NHS visit file has no header; preserve its first record. Use exact polygon-ID crosswalk and site postcode point containment, keeping single-site/single-polygon matches for primary electricity results. Exclude missing days from labels and never impute them as zeros. Separate retrospective associations, lag-only forecasts and same-day diagnostics. Aggregate outputs only.

## Execution notes, 26 November 2026 UTC

- 17:49 onward. Used the archive in the SENSE checkout. Inventory, polygon crosswalk, provenance and regional coverage are in inventory.json. Preserved the original study outputs separately. Streamed tables out of the ZIP and wrote compact local scores.
- Replayed the original four-destination overlap, origin distribution, origin weather, forward demand, and peak and battery analyses. Compared the resulting JSON objects with the earlier mobility2 results. Their repeated inputs and results agree. Historical LSOA origin weights still come from mobility2.zip.
- Ran the expanded national daily visits and strictly matched hospital import and peak ridge forecasts. Compared prior-day information available through D−2 with same-day diagnostic inputs. Repeated hospital import and peak forecasts using archived issued IFS weather. Ran the site-wise elasticity models, multiple-testing correction and distinct-building join.
- Ran visit and profile clustering, before/during/after extreme-temperature comparisons, nearby weather sensitivity, and strikes/Christmas exclusions. Generated two aggregate figures. Added a one-degree lower heatwave threshold sensitivity and calendar-month checks.
- Queued the seven half-hourly hospital variants on each of T0-Gamma, Timestral and Chronos-2. Used one shared A100 lane after a brief initial burst, with the shared-host GPU guard. Native national footfall and original four-destination foundation-model probes use the same lane. Writes finish atomically by site or batch to support retries.
- Unit checks for forecast anatomy, covariates, clustering and extreme events yielded 32 passed and one skipped because its AIFS test fixture is absent.
- 18:24 UTC. Inspected historical meter imputation and found the stored KNN-filled meter can select neighbors after a forecast issue date. Of 12,657 half-hourly forecast origins, 2,074 contained at least one such filled value in the six-week window. Switched the forecast inputs to the raw observed meter history, forward-filled within the issue-time context with a within-context median fallback. Reused calculations only if the archived imputation added no value anywhere in that context. The hospital scorecards require this correction before interpretation. Started a time-limited two-minute second-card burst for the correction; primary inference remains on one guarded card.
- 18:25 UTC. Chose to replay every hospital forecast from raw issue-window meter history so the final scorecards also reproduce the original central-80% coverage and quantile-grid CRPS diagnostics. Files in development/ are superseded partially completed comparisons. Treat only the final root-level scorecards as study results. The second GPU burst ended early. No source input or previous completed study was modified.

## Reproduction

Run from /home/malzn/sense-energy with the licensed archives and SENSE interim/processed datasets mounted. Use the SENSE virtual environment. Timestral and T0 use the locally cached model packages and revisions from the energy-pfn TSFM environment. GPU jobs in this run used the host GPU guard and flock. The examples below are the underlying analysis entry points.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
scripts=code/scripts/research_scope
results=code/reports/updated_mobility
py=.venv/bin/python
extra=/home/malzn/energy-pfn/.venv_tsfm/lib/python3.13/site-packages
for stage in updated_mobility updated_mobility_explore updated_mobility_buildings updated_mobility_weather_check updated_mobility_validation updated_mobility_gate updated_mobility_figures; do
  "$py" "$scripts/$stage.py"
done
"$py" "$scripts/updated_mobility_explore.py" --time-windows
"$py" "$scripts/updated_mobility_explore.py" --heat-minus-one-degree
for event in 'high wind' 'heavy rain' 'snow'; do
  "$py" "$scripts/updated_mobility_explore.py" --event-type "$event"
done
for stage in origin_profiles origin_weather origin_forecast origin_peaks; do
  "$py" "$scripts/mobility_$stage.py" --archive mobility2.zip --output "$results/legacy_$stage.json"
done
"$py" "$scripts/mobility_overlap_footfall.py" --profiles "$results/legacy_origin_profiles.json" --output "$results/legacy_overlap_footfall.json"
for family in timestral t0gamma; do
  "$py" "$scripts/updated_mobility_visit_models.py" "$family" --extra "$extra"
  "$py" "$scripts/updated_mobility_legacy_fm.py" "$family" "$extra"
done
for family in t0gamma timestral chronos; do
  "$py" "$scripts/updated_mobility_models.py" "$family" --extra "$extra"
done
"$py" "$scripts/updated_mobility_score.py"
"$py" "$scripts/updated_mobility_finish.py"
```

- 18:30 UTC. Verified the issued-weather coverage and raw-history audit independently across all 12,657 eligible origins. Held-out ridge date membership is now hashed and monthly error/leave-one-month-out results are saved. Another 24 tests passed for foundation covariates, battery flexibility and special-day sensitivity.

- 19:13 UTC. Completed all national visits and legacy foundation-model runs. Checked national common date/venue keys and compared the legacy JSON with previous outputs. Timestral matched both JSONs exactly. T0-Gamma reproduced headline scores to within 0.003 percentage points, with small numerical differences.

- 20:01 UTC. All requested expanded and legacy runs finished. Validated all three hospital cohorts against exact site, delivery date and arm keys, all seven arms per site-day, physical battery bounds, finite forecast scores, quantile interval counts and correct raw-history provenance. Compared national visit cohorts by date and venue, and hashed all output and runner files. The final suite contains 12,657 common hospital site-days and 144,229 common venue-days. Review readout.md first and manifest.json for the source hash, model revisions, code hashes and local result hashes. The completed artifacts occupy approximately 21 MB. All study compute jobs have exited.

## 27 November 2026 · Chronos-2 national visits follow-up

The first national benchmark covered ridge, Timestral and T0-Gamma. Added the same pinned Chronos-2 checkpoint used in the hospital trial. Replayed the original 84-day context, D−2 cutoff, three feature sets and 40 venue batches. Each venue/issue is an independent Chronos group. Added direct paired comparisons with the prior winner, T0-Gamma own history plus calendar. Reproduce using the existing visit-model entry point with family `chronos`, followed by the study scoring and finish scripts.

Completed at 02:36 UTC. Verified the full venue/day keys and actual counts against the T0-Gamma predictions, a zero-difference CPU parity check between the native and prepared Chronos input formats, and the four-model scorecard. The guarded GPU job exited successfully.

27 November 2026. For the Timestral readout, independently matched daily actuals by venue and date and scored Chronos with lagged peers and T0-Gamma with own history against Timestral with lagged peers using the study’s paired block procedure. Results are in national_timestral_matched_scores.csv; negative differences favor the named challenger. Reused existing forecast files.

27 November 2026. Added the spatial readout, regional map and three CSVs using updated_mobility_spatial.py. Verified the region assignments reconcile to 625 NHS polygons and the stable sample to 593. Tested nearest-neighbor similarity with three neighborhood sizes and residual daily co-movement by distance. No GPU or new source data required.

27 November 2026. Stopped the weather/mobility/traffic demand work at user request. See traffic_demand_handover.md.
