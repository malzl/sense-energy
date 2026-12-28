# Coverage of the 24-hour decision on fev-bench

The [official task file](https://github.com/autogluon/fev/blob/main/benchmarks/fev_bench/tasks.yaml) matches the SHA-256 digest in [the study manifest](../../../icml_public/fev_tasks.json). The local [dataset snapshot](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc) contains files for all 100 tasks. The file size for the unrelated daily M5 task differs from the dataset card. All 25 one-day tasks match the recorded file sizes.

The native forecast covers exactly 24 hours on 25 tasks. Each permits interventions of 2, 4 and 6 hours at its native resolution. Eleven have negative values in at least one test target. Three more have negative prices in the history. This leaves 11 tasks with nonnegative observed values throughout, finite test targets and a positive historical scale from at least five complete days at every origin. We kept whole tasks, including every target channel. We did not change the cutoffs, align days to midnight, truncate longer horizons or remove all-zero outcomes. If only test values determine the sign requirement, 14 tasks qualify.

The six original tasks contribute 4,360 series and window pairs. These include the separate Shenzhen sensitivity, where the source comparison found interpolation across forecast origins. The five further tasks add 4,710 channel and window pairs. This count includes repeated resolutions and dependent channels. It does not measure independent replication.

| Additional task | Series × targets × windows | All zero | Tied maximum | Interpretation |
|---|---:|---:|---:|---|
| redset_5T | 118 × 1 × 10 | 10 | 79 | Query arrivals at five minutes. All 118 series recur in both coarser Redset tasks. |
| LOOP_SEATTLE_5T | 323 × 1 × 10 | 0 | 4 | Traffic series with only ten common dates. The source imputation process has not been verified. |
| bizitobs_l2c_1H | 1 × 7 × 20 | 22 | 34 | Seven channels from a single multivariate record. |
| bizitobs_l2c_5T | 1 × 7 × 20 | 22 | 126 | Same record and dates. Ties limit the scope for a reduction. |
| epf_np | 1 × 1 × 20 | 0 | 2 | Nordic electricity prices. A simulated reduction has no interpretation as curtailed load. |

All-zero windows also count towards ties. The five-minute Redset task provides the closest check of how results vary with resolution. The other four tasks test the mathematical decision with different targets. Only two new tasks use a resolution permitted by the current learned model. The fixed historical forecast supports all five.

## Verification

The [inventory](tasks.csv) records counts, original dates and file digests. For every one-day task we used the official cutoffs and the `fev` 0.10.0 function `past_future_split` that constructs each evaluation window. Every target value and timestamp agreed with direct extraction from the Parquet file, and the final context timestamp preceded the first target by exactly one interval. All six original test arrays matched the stored digests.

For the other five tasks, `extra.panel(task)` returns the metadata, scaled targets and 28 paths from prior dates of the same day type. The historical mean uses the most recent 5–28 complete days before each target. Each output matched the independent `fev_peaks.panel` calculation exactly, including all targets, all historical paths, day offsets and 14-day block assignments. The seven BizitObs channels share one cluster. The check establishes consistency with the distributed benchmark. It cannot establish how each provider handled missing values upstream.

## Available trajectory forecasts

[Archived PathFM arrays](samples.csv) contain 28 paths of 48 steps for 4,686 cases from three separate half-hourly experiments. These arrays do not match the native benchmark windows. The script checked the PathFM weight digest, all batch sizes and finite values. The local TimesFM 3 snapshots point to the same weights. The 11 TimesFM 3 and 13 Chronos 2 pilot tables contain point forecasts and deciles. The clinical Chronos 3 inputs contain 13 marginal quantiles. We found no native PathFM, TimesFM or Chronos trajectories for these fev-bench windows among the local experiment outputs and caches. A new model run would be required for a native trajectory comparison.

## Reproduction

Run in the project environment with `fev==0.10.0` and `datasets==4.8.5`. Supply a local copy of the pinned YAML and the snapshot path through `FEV_CACHE` or use the default Hugging Face cache. The verified task file is also present under `src/pathfm/benchmarks/protocols/fev-tasks.yaml` in the archived PathFM source. The optional `--paths` argument verifies the authorised half-hourly archive. No model fits or downloads occur.

```bash
python -B results/experiments/icml_spans/routes/coverage/inventory.py --tasks "$TASKS_YAML" --paths "$PATHFM_ARCHIVE"
```

## Exact breakpoint storage on five-minute Redset

Run `python -B results/experiments/icml_spans/routes/coverage/compression.py` for the [aggregate comparison](compression.csv). Each of the 1,180 forecasts contains 28 paths of 288 readings. We tested all 18,180 intervals of length 1–72 and 20 capacities of 1%–20% of the historical mean. The reference `encode_day` takes each scaled path divided by 0.20. The decoder integrates the successive covered spans up to each capacity. The direct calculation takes the smaller of the capacity and the difference between the overall maximum and the maximum outside the interval.

Across 429,048,000 expected reductions the largest absolute discrepancy was 9.02 × 10⁻¹⁶ in units of historical mean demand. The largest discrepancy as a fraction of capacity was 1.39 × 10⁻¹⁴. The longest encoded path required 10 triples of a possible 72.

| Representation | Profiles stored | Triples | Raw path bytes | Breakpoint bytes | Dense value bytes |
|---|---:|---:|---:|---:|---:|
| All 28 paths | 33,040 | 40,640 | 76,124,160 | 520,720 | 3,432,384,000 |
| Identical paths counted once per forecast | 19,806 | 24,880 | 45,654,010 | 339,352 | 3,432,384,000 |

Each triple uses two inclusive 16-bit endpoints and one 64-bit upper level. We allow one byte for the number of triples per path, including empty paths. Both compacted formats include one byte per multiplicity and one per forecast for the number of distinct paths. Raw readings and dense expectations use 64-bit floats. Sizes describe packed arrays with shared dimensions, capacity grid and normalisation, without file headers or general data compression. The compact representation preserves these peak reduction values. It cannot reconstruct the original readings. The observed ratios depend on this distribution of profiles and on the maximum capacity.

## Archived half-hourly forecasts

Append `--paths "$PATHFM_ARCHIVE"` to the compression command to recreate [the aggregate checks](compression_forecasts.csv) for the three archived PathFM samples and the full clinical test panel. Every forecast has 28 trajectories with 48 readings. The check covers all 510 intervals up to six hours and all 20 capacities. We used the same nonnegative PathFM forecasts and historical scales as the paired evaluation. The full clinical check uses Chronos 3 marginal quantiles rearranged by historical error ranks.

| Panel and forecast | Cases | Triples per path | Breakpoint bytes | Raw path bytes | Dense value bytes |
|---|---:|---:|---:|---:|---:|
| SENSE PathFM | 1,540 | 3.77 | 1,992,940 | 8,279,040 | 125,664,000 |
| UCI PathFM | 1,280 | 3.71 | 1,632,104 | 6,881,280 | 104,448,000 |
| Redset PathFM | 1,866 | 1.50 | 992,520 | 10,031,616 | 152,265,600 |
| SENSE Chronos 3 with error ranks | 21,240 | 3.65 | 26,667,660 | 228,372,480 | 1,733,184,000 |

The table compares all 28 profiles against their actual archive precision, 32 bits for PathFM and 64 bits for the rearranged Chronos 3 paths. The CSV also gives the 64-bit evaluation input size for PathFM and the size if the two endpoints each use a single byte. It reports both the unmodified set of trajectories and the version that counts repeated trajectories only once per case. Neither clinical forecast has any identical trajectories within a case or any empty chains. The extra bytes for counts therefore increase storage for these forecasts.

Across all 264,445,200 half-hourly expected reductions the largest absolute discrepancy was 3.05 × 10⁻¹⁶ in units of historical mean demand. These checks test the representation of existing forecasts. They do not measure forecast accuracy or savings on a new sample. The paired SENSE cases also belong to the full clinical test panel.

## Comparisons with simpler ways to store only the relevant readings

A comparison with the full trajectory gives an incomplete picture. A window of up to six hours cannot use every feature of a trajectory. We therefore checked three alternative representations of the same capped gaps, with one bit per time step to indicate the retained positions and 64 bits for each retained value. The [storage comparison](records.csv) uses the original precision of each archive. No case is deduplicated.

First, the largest capacity $D$ provides a cutoff for the distance below the peak. Each gap $g_t=M-y_t$ with $g_t\ge D$ can be discarded. Second, only strict new minima of these gaps when read from the left or the right can determine a maximum outside a window. The two sets of record positions are sufficient, since the outside gap is the minimum over a prefix and a suffix.

Third, define $q$ as the maximum capped gap over all windows of length $H$. Every shorter interval is contained in some such window, so no shorter action can achieve more than $q$. Retain only records strictly below $q$. Encode $q$ in place of one zero gap using the negative value $-q$. An empty mask denotes $q=0$. Reconstruct the capped prefix and suffix minima with initial value $q$. The script checked every reconstructed prefix and suffix against the direct calculation on every path. This implies equality for all windows and capacities in the stated class.

On the 21,240 SENSE forecasts the last method uses 20.95 MB, compared with 26.67 MB for the standard span format and 22.32 MB if the two endpoints each use one byte. On five-minute Redset the corresponding figures are 1.52 MB for the mask and 0.52 MB for the span format. The most compact storage scheme depends on the series and the resolution. All sizes refer to uncompressed numeric payloads in decimal MB. These alternatives preserve peak reduction values without reconstructing the original trajectories. Use `python -B records.py "$PATHFM_ARCHIVE"` from this directory.
