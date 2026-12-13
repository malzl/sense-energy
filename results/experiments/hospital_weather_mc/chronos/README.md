# Day-ahead Chronos-3 Large and the ensemble mean

The comparison tests two individual future temperature paths from the same 00 UTC ECMWF IFS ENS open-data run on a 0.25° grid. The control uses member 0. The mean gives each of members 0–50 equal weight. Both include the 15 half-hours from 16:30 local time to midnight and the 48 target half-hours. Six-hour temperature values at steps 12–48 were linearly interpolated in UTC. The earliest input step was 15.5 h in summer. The full set was assumed available by 08 UTC.

The V2 meter history, holiday indicator and previous issued TIGGE control temperatures were held fixed. This is a change to the 63 future inputs only. The two new arms use the V2 frozen Chronos-3 Large checkpoint with 32,768 half-hours of context, bfloat16 and identical batch composition. Cross-learning, trend differencing, symmetric averaging and context upsampling were disabled. This test passes a single forecast path to the model. Evaluating a mixture of conditional demand distributions would require additional model runs.

We drew 40 of the 340 scored dates without replacement using NumPy default_rng(413). The 48-hour temperature field was unavailable on runs for target dates 19 November 2025 and 3 and 5 January 2026. We retained all 2,755 eligible site-days with scored readings and complete paths on the remaining 37 dates. These cover 77 sites in 18 trusts with 69–77 sites per date, 24–37 dates per site and 130,840 matched readings. No sampled date was a bank holiday.

The primary contrast is ensemble mean minus open-data control in percentage points of scaled CRPS. Lower values favour the mean. The other contrasts use archived forecasts. The TIGGE and open-data controls differ by 0.268 °C on average in absolute value over scheduled target slots, so the archived contrast also changes the weather source. Scores use the original 13-quantile CRPS integration and weight sites equally. Paired 95% percentile intervals use 3,999 shared resamples of the 21 occupied 14-day calendar blocks anchored on 1 June 2025. These describe date variation conditional on the matched sample. Coverage and width use all matched half-hours.

## Results

The ensemble mean yielded a scaled CRPS of 7.954% and the control 7.965%. The paired change was −0.011 percentage points (95% interval −0.042 to +0.028), with lower scores at 48 of 77 sites. Seven- and 28-day blocks gave similar intervals. There was no clear evidence of an incremental gain from replacing the control by the ensemble mean. Both arms improved on the archived calendar forecast (8.459%). The archived TIGGE control scored 7.963%.

With the original batch composition, a replay of 33 site-days reproduced all 20,592 archived quantile values exactly. Replaying a subset of 20 of those site-days in new batches gave identical results on both GPUs but changed scaled CRPS by −0.015 points relative to the archive on that small subset. The paired comparison between the two new arms uses identical batch boundaries. Treat comparisons with the archived arms as secondary.

See [scores](scores.csv), [paired differences](paired.csv), [replay](replay.csv) and [batch alignment](alignment.csv). Each new arm took approximately 517 seconds on a separate A100 40 GB GPU.

## Reproduction

The scripts are under `code/scripts/hospital_weather_mc/chronos/`. Run `inputs.py` and `compare.py` with the project Python, and the GPU scripts with `~/fm-envs/chronos3/bin/python`. The order is `inputs.py`, then `forecast.py control` and `forecast.py mean` on separate GPUs, then `compare.py` and `align.py`. Each GPU process uses visible device 0. Outputs are created exclusively in this folder. Use a fresh output directory to avoid overwriting stored files.

Only the CSVs are aggregate results. The arrays follow the selected V2 case order and are internal. In `paths.npz`, ix is the zero-based row position in the eligible V2 day-ahead test archive.
