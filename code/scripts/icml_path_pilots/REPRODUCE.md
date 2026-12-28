# Reproduction and score definitions

The [results](RESULTS.md) summarise the pilots. All paths below start at the repository root. Case records, model inputs, fitted weights and individual forecasts remain in the private experiment directory. The scripts use the existing licensed data on this machine. A checkout alone cannot reproduce the clinical results.

## Inputs and selection

- The clinical sources are the SENSE electricity panel, historical series and site register under `results/experiments/hospital_forecast_v2/`. The case table, level forecasts, aggregate forecasts and masks are in `results/experiments/icml_scout/tomography/cache/{base,large}_c8192_test/`. We used the Large cache only for the projection comparison. The issue index is 16 half hours before the first target. The last donor index must be no later than the issue index.
- The 31 public source files and previous item lists are under `results/experiments/icml_scout/public/{data,scores_base}/`. The selection requires complete targets, a finite last observation, a finite threshold and positive finite seasonal error. Each task contributes at most 256 evenly spaced eligible item windows. We regenerated the indices from this rule and compared them with the stored selections. The coverage audit checked the public source files for all 100 tasks in the release. Of these, 94 have a complete set of six reference metrics. We evaluated all six metrics only on the matched 31 task pilot.
- The [public data notes](PATHFM.md) specify the pinned benchmark, model weights, original scorer and seven extra tasks. Each additional target channel is treated as a separate univariate series. The models receive the history of the target alone. We average scores over items, then channels within windows, then windows within tasks. The seven extra tasks retain all eligible cases. The choice of those tasks followed inspection of the original results.
- We used a maximum of 8,192 previous observations. Native context limits still apply. The model revisions appear in `panel.py` and `forecast.py`. The Chronos runtime is the local installation in `~/fm-envs/chronos3`. The project environment supplies NumPy, pandas, SciPy, Numba, fev and pytest for CPU computations. The two environments have different dependencies.
- For the learned network we drew 1,280 training histories and 256 validation histories for each of six combinations of horizon and gap. Half were simulated and half came from M4 hourly. The same 7,680 training histories were queried on three models, with 24 intervals per forecast. The resulting 552,960 labels include repeated series, origins and model inputs. We used 366 M4 series for training and 48 for validation. The validation set used separate simulation seeds. The final model minimised average validation pinball loss across 21 quantiles and four standardised targets. We checked for identical histories at the last 384 observations in development and evaluation. This check cannot establish what the original model developers used for pretraining.

## Forecasts and decisions

Each ensemble contains 32 equally weighted paths across a common future interval. The reconstruction starts with a Gaussian autoregression whose coefficient minimises the squared discrepancy from forecast distributions of means, maxima and minima over 12 candidate coefficients. For Chronos-3 Base we use the aggregate head. For Chronos-2 and Timestral we use the learned forecasts. The optimiser then adjusts the paths for 96 Adam steps to minimise the squared differences between ordered samples and fixed quantile values at the midpoints of 32 probability intervals. Each marginal or aggregate distribution has equal weight. The sum is divided by interval length before comparison. The extended loss includes the maximum absolute difference only within contiguous intervals. The clinical forecasts have a zero floor. This optimisation has no global optimality or score guarantee.

The pilot masks comprise adjacent pairs, dyadic windows, selected prefixes, lagged pairs and the complete horizon. The full clinical comparison uses the original 221 estimation masks, with 48 reserved masks excluded. We queried the largest change for each contiguous mask. We compare forecasts within each run. The overlapping 2,048 cases have small differences in input quantiles and a different set of windows. The [baseline notes](BASELINES.md) describe the differences and sampling rules.

Empirical CRPS uses the mean absolute deviation of the 32 members from the outcome minus half the mean absolute difference of all ordered member pairs, including the diagonal. The three public CRPS measures reproduced the released implementation within numerical tolerance. We divide public level quantities by the historical seasonal error. We divide clinical level quantities by the fixed scale for each site and multiply by 100. Clinical totals refer to sums of all 48 imports relative to the half hour scale. Time and duration use the native number of steps. First passage is the first strict crossing of the maximum of the most recent observed horizon. If a trajectory never crosses, its first passage time is the horizon plus one.

To choose a ceiling, we simulate all ensemble members for each of 64 equally spaced thresholds. The range starts at the smallest forecast peak less the discharge limit, subject to a zero floor, and ends at the largest forecast peak. The battery expends the minimum of the excess above the ceiling, the remaining energy and the discharge limit. The limit is 0.2 units per half hour and initial energy is 0.8 units. Each unit equals the historical mean half hour import at the site. We compute the lowest peak with perfect foresight from the ordered loads, the power limit and cumulative excess energy. The captured share is the ratio of the two equally weighted averages of site mean reductions. The trust analysis uses independent and joint pairing of intact paths as described in [the trust note](TRUST.md).

For a loss, the gain is 100 times one minus the ratio of the proposed and reference scores. For the six public scores we take the geometric mean of task and metric ratios before this conversion. The battery comparison uses a difference in percentage points. Public intervals draw sources with replacement, retain every resolution of each sampled source and weight tasks equally. Clinical intervals use one exponential weight per trust times one per common 14 day period. Case weights also include the inverse of the observed number of days at the site. We reuse weights across paired methods. Intervals use the 2.5th and 97.5th percentiles over 3,999 draws. The separate trust peak analysis uses 10,000 resamples of the 12 trusts.

## Execution

Use a fresh output directory for a new experiment. Several stages reuse complete files when present. The commands below assume the data caches already exist. Use the exact source and weight revisions from [the PathFM notes](PATHFM.md) if the temporary checkout is no longer available. The only required GPU is physical GPU 0.

```bash
umask 077
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=code/scripts/icml_path_pilots
GPU="$HOME/fm-envs/chronos3/bin/python"
CPU=.venv/bin/python
REPO=/tmp/paths-XcKXbusG/PathFM
WEIGHTS=/tmp/sense-pathfm300-20261218
TS="$HOME/.cache/uv/git-v0/checkouts/0c0a38ed9ae0c32d/a534bdb/src"
"$CPU" -B "$P/panel.py"
PYTHONPATH="$TS" "$GPU" -B "$P/forecast.py"
PYTHONPATH="$TS" "$GPU" -B "$P/learn_data.py"
"$GPU" -B "$P/functional_head.py"
"$GPU" -B "$P/synthetic.py"
"$GPU" -B "$P/baselines_full.py" forecast
"$GPU" -B "$P/full_increment.py"
"$CPU" -B "$P/baselines_run.py"
"$CPU" -B "$P/baselines_extra.py" pilot
"$CPU" -B "$P/baselines_extra.py" shuffle
"$CPU" -B "$P/baselines_full.py" controls
"$CPU" -B "$P/synthetic_controls.py"
"$GPU" -B "$P/synthesis.py"
"$GPU" -B "$P/synthesis.py" --models base --tasks sense_full synthetic
"$GPU" -B "$P/check_gpu.py"
"$GPU" -B "$P/pathfm_matched.py" --repo "$REPO" --weights "$WEIGHTS"
"$GPU" -B "$P/pathfm_matched.py" --repo "$REPO" --weights "$WEIGHTS" --full-sense
"$CPU" -B "$P/pathfm_check.py" --repo "$REPO"
"$CPU" -B "$P/pathfm_check.py" --repo "$REPO" --full-sense
```

Next run the CPU commands in [the projection note](PROJECTION.md) in the project environment. They generate discrete CDF scores, path samples and finite examples. Then run the remaining scoring commands.

```bash
for group in controls projection alternatives
do
  "$CPU" -B "$P/pathfm_public.py" --repo "$REPO" --group "$group"
done
"$CPU" -B "$P/evaluate.py"
"$CPU" -B "$P/evaluate.py" --models base --tasks sense_full
"$CPU" -B "$P/evaluate.py" --models base --tasks sense sense_full --groups rank
"$CPU" -B "$P/evaluate.py" --models base --tasks synthetic --groups controls direct alternatives oracle projection
"$CPU" -B "$P/prefix.py"
"$CPU" -B "$P/decision.py"
"$CPU" -B "$P/trust.py" --groups pathfm shuffle controls projection rank alternatives
"$CPU" -B "$P/aggregate.py"
"$CPU" -B "$P/extension.py" prepare --repo "$REPO"
"$GPU" -B "$P/extension.py" forecast --repo "$REPO" --weights "$WEIGHTS"
"$GPU" -B "$P/cadence.py" forecast
"$CPU" -B "$P/cadence.py" controls
"$GPU" -B "$P/cadence.py" paths
"$CPU" -B "$P/cadence.py" score
"$CPU" -B "$P/sensitivity.py"
"$CPU" -B "$P/verify.py"
"$CPU" -B "$P/check_tables.py"
"$CPU" -B -m pytest -q -p no:cacheprovider "$P"
```

## Outputs

The tables are in [the private summary directory](../../../results/experiments/icml_path_pilots/summary/). No case identifiers appear in the summary tables. Use the following mapping for the comparison files.

| File | Contents |
|---|---|
| `public.csv`, `public_paired.csv` | Scores by task and paired changes across tasks |
| `sense.csv`, `sense_paired.csv` | Common 2,048 site days for all three models |
| `sense_full.csv`, `sense_full_paired.csv` | All 18,535 eligible days including the simulated decision |
| `synthetic.csv` | Scores for switches, sawtooth, heavy tails and persistence, in that order |
| `cadence.csv`, `sensitivity.csv` | The seven extra tasks and comparisons with the original set |

In the tables, `base` denotes Chronos-3 Base, except for `base.pathfm`, which is a separate PathFM forecast stored once for comparison. The names `recon`, `recon_increment` and `recon_learned` refer to aggregate reconstruction, the additional query for absolute changes and the learned change forecasts, respectively. For models without a native aggregate head, `recon_increment` uses all four learned forecasts. The entry `reordered` uses only the ranks of the reconstructed paths. The column `three` combines the two energy scores and the variogram score. The columns `peak_coverage` and `ramp_coverage` describe the empirical fraction inside the interval from the fourth to the 29th ordered member and have no common nominal coverage across sampling schemes.

The optional script `pack.py` compresses the new quantile caches after the analyses finish. It verifies each stored member against the original size and checksum before replacing the container. It does not modify any of the pre-existing source data.
