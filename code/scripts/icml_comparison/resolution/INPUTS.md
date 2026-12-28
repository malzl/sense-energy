# Matched sampling intervals for 24-hour forecasts

The experiment changes the interval between consecutive observations from
the same series. Within a source we hold the forecast origin, preceding
history in calendar days, target period, item and target channel fixed.
The inputs cover 880 public cases and 847 clinical site-days. Each case
appears at two to four resolutions, which gives 4,534 forecasts per method.
Each archive contains the cases in the same order as the other archives
for that source.

## Data selection

Public observations come from [the fev data version used by PathFM](https://huggingface.co/datasets/autogluon/fev_datasets/tree/f71c0fff4cf81283a2c43e7f3a73aa4f9826aef8).
We verified local file hashes against the pinned metadata in the earlier
[public input audit](../../icml_path_pilots/PATHFM.md). We used the fev
forecast windows from one source task throughout each comparison. The
table reports the number of cases after sample selection and the number
of distinct series IDs. Each ETT series has seven target channels. Rows
from the same series at different origins are repeated observations.

| Source task | Minutes between observations | History in days | Eligible cases | Cases per interval | Series IDs |
|---|---|---:|---:|---:|---:|
| LOOP_SEATTLE_5T | 60, 30, 15, 5 | 28 | 3,230 | 200 | 154 |
| redset_5T | 60, 30, 15, 5 | 28 | 1,162 | 200 | 99 |
| ETT_15T | 60, 30, 15 | 85 | 280 | 140 | 2 |
| solar_with_weather_15T | 60, 30, 15 | 85 | 20 | 20 | 1 |
| entsoe_15T | 60, 30, 15 | 85 | 120 | 120 | 6 |
| kdd_cup_2022_30T | 60, 30 | 170 | 1,339 | 200 | 106 |
| SENSE | 60, 30 | 170 | 18,468 | 847 | 77 |

We kept whole days up to the 8,192-step context limit at the native
frequency. We required a finite final observation, complete 24-hour
outcomes and a positive finite seasonal scale. We excluded 18 redset
cases with fewer than 28 days of history and one KDD case with an
incomplete target. For KDD we used the first 24 hours of each existing
48-hour forecast window. We drew up to 200 cases per public source with
equal integer quotas by window and target channel. We sampled without
replacement with a seed derived from 729 and the original task index.
The solar and ENTSO-E samples include every case. Only target histories
enter the forecasts.

The SENSE pool starts with the 18,535 site-days of the full clinical
pilot. Each has complete outcomes and 64 earlier days eligible at the
original forecast cut-off. We excluded 67 target days on which the clock
changed. We selected 11 evenly spaced eligible dates at each of 77 sites
in 18 trusts. This gives 205 distinct target dates. Site and trust codes
are integers, and the calendar blocks span 14 days from the earliest
selected date. The existing half-hourly panel uses local clock time. Its
history array fills missing observations with earlier readings only.
Across the selected histories, 1.40% of half-hourly readings required
that treatment. Clock changes can occur in the history.

## Time alignment and missing observations

Each coarser series uses the last observation in each successive group
of native steps. For example, the 15-minute Seattle series uses the third,
sixth and subsequent third values of the original five-minute series.
This keeps the final observed value and the final target value fixed at
every resolution. No frequency requires interpolation. The resulting
observations retain their native units. In particular, the hourly SENSE
series samples one half-hourly import per hour. It does not measure total
electricity imported over that hour. Peak and ramp targets must therefore
refer to sampled values. The maximum absolute change between consecutive
samples spans a different time interval at each resolution.

For SENSE both histories end with the 15:30 to 16:00 interval. There are
16 intervening half hours or eight intervening hours before the target
day. The hourly forecast uses the second half-hourly value of each hour.
The matched forecast origin is 30 minutes earlier than in the main pilot.
Each history contains 169 complete earlier days aligned to midnight.
The other sources have no gap. In KDD, 0.71% of input observations are
missing. The native input retains those missing values. The daily
transform in `paired.blocks` uses only complete days, with 161–170 days
at 30 minutes and 162–170 days at 60 minutes. The medians are 166 and
167 days respectively. All other public histories have 28 or 85 complete
days. No selected context is constant.

The public scale is the absolute seasonal error from the full native
history at the forecast origin. The clinical scale is the site scale in
the original roster. Each scale stays fixed across grids. The shared
duration and first passage threshold is the 90th percentile of the
finest context in `paired.load_data`. The archive also contains a separate
`tau` field for the trailing 24-hour maximum at its own resolution.
The two thresholds serve different purposes.

## PathFM replication

We used the [original PathFM source](https://github.com/autogluon/PathFM/tree/8a3a42c05ce84981bc0fa292d5503b3f2ea22a8b)
and [PathFM-300M weights](https://huggingface.co/autogluon/pathfm-300m/tree/7a365c501033584acae524dc5fb7331306cf7156).
For each grid the model recomputes 32 native trajectories with no
cross learning. The sampler uses one parallel step, stratified Gaussian
inputs, seed 42, batches of 64 and a token budget of 32,768. We reset
the stream to the original task index for each grid, with index 100
for SENSE. All samples are float32 in case, member and time order.
The SENSE forecast covers the gap and the target. We remove the gap
before we save the paths.

The sampler applies a random permutation of the 32 Gaussian strata to
each coordinate. The first 8 and 16 members form nested subsamples of
the same forecast. Those subsets start from 32 strata. A separately
generated forecast with 8 or 16 strata would use a different design.

Use the following commands at the project root. Private outputs remain
under `results/experiments/icml_comparison/resolution/`. The manifests
`alignment.json` and `pathfm/manifest.json` record settings and hashes.
The check verifies agreement of the original observations, case indices,
thresholds, context lengths, forecast horizons and path archives.

```bash
P=code/scripts/icml_comparison/resolution
R=/tmp/paths-XcKXbusG/PathFM
W=/tmp/sense-pathfm300-20261218
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
.venv/bin/python -B "$P/aligned.py" --repo "$R"
.venv/bin/python -B "$P/paired.py"
CUDA_VISIBLE_DEVICES=0 "$HOME/fm-envs/chronos3/bin/python" -B "$P/pathfm_aligned.py" --repo "$R" --weights "$W"
.venv/bin/python -B "$P/check_alignment.py"
```
