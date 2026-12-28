# Comparing temperature forecasts after calibration

[Read the two-page report](update.pdf). The study uses only public station observations and archived ECMWF IFS temperatures. It leaves the ICML manuscript unchanged.

## Interpretation for the paper

The most relevant result is that reuse also changes comparisons after statistical calibration of a fixed forecasting system. An empirical correction based on the early forecast errors always shifts the comparison towards that forecast on the calibration records. The opposite holds for errors from the later forecast. The equation on page 2 gives the leave-one-out comparison without refitting. It holds for a common additive empirical distribution and fixed point forecasts. Its novelty relative to previous work remains to be assessed.

We examined this mechanism after seeing the results for the nine-decile correction. The tests of the exact formula use every available complete two-day period in the earlier sample and an illustrative analysis in groups of eight. In each station we sorted periods by date, took consecutive disjoint groups of eight and set aside the final incomplete group. With the full sample, the gain from the update remained positive both before and after the correction. The reversal in the smaller groups is an example of a possible decision error. This is a retrospective analysis.

## Inputs and comparison

- NOAA [Global Historical Climatology Network hourly records](https://registry.opendata.aws/noaa-ghcnh/) for 2025, selected as in the main study. We verified all 64 station files against the existing manifest. The later comparison includes all 969 eligible forecasts at 58 stations.
- ECMWF [Integrated Forecasting System](https://open-meteo.com/en/docs/ecmwf-api) at 9 km, accessed on 21 December 2026 via the [Open-Meteo Single Runs archive](https://open-meteo.com/en/docs/single-runs-api). The 152 cycles cover a calibration period and the later comparison. We used the nearest cell and disabled height adjustment. The station correction uses only errors from the earlier period. Results refer to the archive and assumed decision times. Actual operational publication timestamps were unavailable.
- The [ECMWF dissemination schedule](https://confluence.ecmwf.int/pages/viewpage.action?pageId=540563812) gives timing context. The early forecast uses the 00 UTC run from the previous day and the midnight forecast uses the 12 UTC run from that day. Both are evaluated against the same targets. Updating an atmospheric model differs from adding observations of a single station.
- Chronos-Bolt Tiny results are based on the original archived losses and 20 new fits with both forecasts for each day, under the same validation rule. The neural comparison uses five folds and four repetitions. For both Chronos-Bolt and the IFS decile forecasts, the endpoints of the nine-decile distribution carry mass 0.15 each and the other seven points carry 0.10 each. CRPS is in degrees Celsius.

## Files

- later.csv contains the subsequent quarter. The separate row uses the two cycles with their respective error deciles. Early and late use one correction for both runs. Pooled uses errors from both. The suffix on_hour identifies the sensitivity analysis at the nominal hour. The mae rows report point errors. All other rows are based on CRPS. Positive percent means the midnight forecast is more accurate. Positive mid_vs_pretrained reports the relative reduction in midnight CRPS compared with the pretrained model. The entries ending in vs_ifs are differences in score units.
- bolt.csv compares training with withheld dates in the earlier NOAA study sample. calibration.csv uses the 30 earlier two-day periods for the statistical correction. The weights on 14-day periods and stations vary together over 3,999 draws with fits fixed. These intervals describe variation in the comparisons and exclude uncertainty from refitting on new years.
- empirical.csv gives expectations over equal-size calibration subsets for the complete empirical distribution of errors. The figure uses stations with at least 25 complete periods. The estimates for samples of at least 9 and at least 17 periods use more stations. The bands reweight stations and 14-day periods in both calibration and evaluation. They use five time blocks.
- leaveout.csv compares the exact identity with explicit removal of each two-day period for all stations. A size of zero indicates all complete periods per station. The correction using the full empirical distribution is distinct from fitting nine deciles.
- coverage.csv contains the match counts by zero-based target day in 2025. All 46 dates matched. ifs.csv is the subset of later.csv for the weather runs alone.

## Reproduction

The scripts are under code/scripts/icml_comparison/weather_update in the shared repository. Run cases.py and forecast_runs.py with an Open-Meteo credential, then both_times.py with one visible GPU. Next run verify.py, exact.py, leaveout.py and plot.py. The project requires the pinned NOAA files and the original saved Chronos forecasts. Only public NOAA coordinates are sent to the weather archive. The archive and forecasts remain local. The aggregate package includes all files necessary to build update.tex with two passes of pdflatex.

