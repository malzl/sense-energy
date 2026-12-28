# Forecasts at successive issue times

The analysis follows issue_protocol.md. Scripts for Chronos-2 and Bolt run from code/scripts/icml_comparison/recall. The weather experiment uses the public code alongside the manuscript. Full scores are private, under issue_c2 and issue_bolt. Aggregate results only belong in the manuscript package.

The temporary working directory is /tmp/chronos-study.HAsuElNI. It contains the original manuscript (paper-before), the staged revision (work), logs (bolt0.log, bolt1.log, c20.log, c21.log, weather0.log, weather1.log), and the weather runs (public/issue_weather). The c2 and weather sessions run independently under tmux. Each fork handles complementary folds. The complete experiment has 160 Chronos-2 fits, 40 Bolt replays and 80 public weather fits.

Two initial jobs stopped during an equality check when validation records changed batch positions between scoring and checkpoint selection. The complete comparison starts again at the initial weights under issue_c2_exact, with fixed positions, independent validation scoring and the original tolerance. The earlier issue_c2 files are excluded. The new logs end with x.

Completed on 21 December 2026. Both corrected Chronos-2 processes returned zero and saved a total of 160 fits. All 40 Bolt replays matched the original endpoints and validation choices. Both sets of Portuguese aggregate summaries have been independently rebuilt from the public input and the saved public scores. The public temperature study has 80 fits and one evaluation of the initial weights under issue_weather. The final summaries in this directory use the same CSV files as the manuscript. The model comparison with different learning rate schedules uses the separate earlier experiment.

To regenerate summaries, use the public scripts for the public inputs. For authorised local analysis of both electricity datasets, run issue_summary.py from the private recall code with access to the private forecast_transfer, comparison_checks and forward modules. The main release omits the private input adapter and all raw scores.
