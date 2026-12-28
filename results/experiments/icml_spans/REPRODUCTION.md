# Reproducing the peak span experiments

The archive supports three tasks without clinical data. You can check the mathematical examples, regenerate the figures from aggregate results and repeat the public experiments from the source records. The NHS analysis and transfer from the NHS to the public datasets require restricted inputs. No case records, model weights or fitted checkpoints accompany the archive.

## Environment

Run the Bash commands from the directory that contains `results/`. Keep `icml_spans`, `icml_public` and `icml_trajectories` together under `results/experiments/`. Start with a fresh extraction. The scripts write into these directories, so the first block preserves the supplied summaries and public data manifests for comparison.

The study ran on Linux x86-64 with Python 3.13.13 and PyTorch 2.5.1+cu121. All computations used the CPU. The command below selects the CPU build of PyTorch. To match the original build on Linux, substitute `cu121` for `cpu` in the package index URL. Numerical differences can arise across builds, processor types and thread settings. The public panels, source cache, features and checkpoints together occupy about 2 GB in addition to the Python environment. The optional PathFM comparison requires additional space for the model and scenarios.

```bash
set -e
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install numpy==2.5.3 pandas==2.3.3 pyarrow==25.0.1 \
    matplotlib==3.11.1 scipy==1.18.1 tzdata==2026.3
export S=results/experiments/icml_spans
export U=results/experiments/icml_public
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.matplotlib"
mkdir reference
cp "$U"/*.json "$S"/summaries/*.csv reference/
```

Keep these environment variables set for subsequent commands. The training and scoring scripts set three PyTorch threads and one interop thread. Leave Python assertions enabled. Use a fresh extraction if you change the panel or feature definitions. The historical forecast routine reuses `ranks.npz` if present and assumes that `other.npz` came from the same run.

## Checks and figures without observations

```bash
python "$S/verify.py"
python "$S/verify_theory.py"
python -B "$S/verify_budget.py"
python "$S/figures.py"
python "$S/contrasts.py"
python "$S/compatibility_figure.py"
python "$S/hospital_figure.py"
python "$S/compatibility.py"
python "$S/transforms.py"
```

The first two scripts check the counterexamples, the sampling calculation at one, four and eight observations, 271,320 transformed values, gradients, interval sums and finite rank constructions. The third script checks the 40 kWh example in Appendix A, the distinction between expectations and point probabilities, abstention, ties and both cost integrals by numerical quadrature. The plotting scripts generate `windows`, `hospital`, `coverage`, `comparisons`, `compatibility` and `runtime` in `icml_spans/plots/` as PDF and PNG. Without all three sets of test labels, the coverage plot reads the supplied `summaries/duration_profiles.csv`. The comparisons use the three supplied tables of aggregate scores. The compatibility figure uses the supplied compatibility tables. To reproduce the manuscript timing plot, use the supplied timings before the final command. The source figures for the manuscript use the embedded fonts described below.

The final command checks 276 grid shapes and compares the nested probabilities with the dense implementation. It replaces `summaries/complexity.csv` with local CPU timings for batches of 16. Run `contrasts.py` again to plot those timings. The benchmark measures the forward transform. The fitted networks in `peak_spans.py` use the dense containment matrix at 48 time steps.

## Original fev-bench windows

The [six task specifications](../icml_public/fev_tasks.json) preserve the published configurations, file locations, dataset revision and SHA-256 digests for the Parquet files and held-out arrays. The [data notes](../icml_public/sources.md) give the sources. The default cache is `.cache/fev-peaks`. To use a local copy, set `FEV_CACHE` to a directory with the relative file paths in the manifest and the reference file `sz_speed.csv`. The inputs are public. The scripts fetch and verify any missing files. Keep the 48-step programs in the default environment. Each benchmark process sets its own resolution before importing the forecasting code.

```bash
python -m pip install fev==0.10.0 datasets==4.8.5
python -Bu "$S/fev_peaks.py" --verify
python -Bu "$S/fev_peaks.py"
python -Bu "$S/fev_control.py"
python -Bu "$S/fev_electricity.py"
python -Bu "$S/shenzhen.py"
python -Bu "$S/verify_native.py"
python -Bu "$S/benchmark_tables.py"
```

The initial verification checks the native targets against the saved digests. The training script fits nested spans and direct prediction with three seeds per task. The permutation experiment uses the official evaluation library on a local mirror. It checks every test target and ranks the 28 readings at every time. The intact, sorted and ten randomly shuffled sets have identical empirical marginals. The script therefore scores their common nine deciles once with the official scaled quantile loss. The ordinary median supplies the point forecast. Only the historical arrangements produce forecasts for the individual readings. The nested model predicts span distributions. Its CRPS and decision outcomes are separate from the benchmark metric.

The ENTSO-E sensitivity script computes the change in mean benefit when each country or start date is omitted in turn. It checks all ten means against the permutation experiment. The first five tasks give the 2,800 cases in Table 1. The separate Shenzhen task contributes 1,560 cases. The source sensitivity fits on the same road identifiers and dates after restoring the original zero codes, for six additional fits. It does not contribute additional independent cases. The last two commands check the features, labels and literal reductions and assemble Tables 1, 8 and 9. For a quick run, pass one task identifier, such as `entsoe_15T`, to each of `fev_peaks.py`, `fev_control.py` and `verify_native.py`. Use `shenzhen.py --verify` to check the data alignment without model fitting. The six native tasks and Shenzhen sensitivity add approximately 1.8 GB of work files.

| Task | Resolution | Training profiles | Series at test | Test windows per series |
|---|---|---:|---:|---:|
| ENTSO-E | 15 min | 2,190 | 6 | 20 |
| Solar with Weather | 15 min | 365 | 1 | 20 |
| Solar with Weather | 1 h | 365 | 1 | 20 |
| Redset | 15 min | 5,135 | 126 | 10 |
| Redset | 1 h | 2,508 | 138 | 10 |
| Shenzhen | 15 min | 2,496 | 156 | 10 |

The date of the first observation defines day type. The earliest test observation across a task limits all pooled training labels. Each series contributes up to 365 eligible training days. The last five to 28 complete profiles before each forecast determine the mean scale and the historical forecast. With short histories we take 28 evenly spaced midpoints with replacement from the available profiles. All test cases enter the estimates, including profiles of zero counts. The two resolutions reuse series. The same Redset release also contributes to the separate half-hour experiment. Do not combine counts or intervals across these experiments.

## Half-hourly public experiments from source data

The [public data notes](../icml_public/sources.md) give the sources, licences and selection rules for UCI Electricity and Amazon Redset. The first command downloads the two files over HTTPS and verifies both SHA-256 digests. If the files are already available, place the UCI ZIP at `.cache/icml-public/electricityloaddiagrams20112014.zip` and the Redset Parquet file at `.cache/icml-public/redset/15T/train-00000-of-00001.parquet`. The manifest comparison checks the selected identifiers and the hash of each array of half-hourly values.

```bash
python -Bu "$U/prepare_public.py" --cache "$PWD/.cache/icml-public" --out "$U" redset electricity
for d in redset electricity
do
    cmp "reference/$d.json" "$U/$d.json"
done
python -Bu "$S/public.py" redset electricity
python -Bu "$S/score.py" history redset electricity
python -Bu "$S/timing_policy.py" electricity redset
```

Each panel starts with 64 series. A case requires a complete target day and 28 complete historical days that end at least two days before the target. At least three of those days must match the target day type (weekday or weekend). Each series uses a fixed mean from complete days before the training period, with the day immediately before that period excluded. The timing check holds the historical trajectories fixed and compares a window chosen for peak timing with one chosen for expected reduction.

| Panel | Training dates | Training cases | Test dates | Test cases | Test series |
|---|---|---:|---|---:|---:|
| Redset | 31 Mar to 29 Apr 2024 | 1,918 | 30 Apr to 29 May 2024 | 1,866 | 63 |
| Electricity | 2013 | 23,232 | 2014 | 23,232 | 64 |

Fit the five models in each domain with all training labels and three seeds. For a shorter check, use only `redset` in the loop and the subsequent commands. The first argument to `score.py` after the script name identifies the test domain. The second identifies the domain used to fit the models.

```bash
for d in redset electricity
do
    python -Bu "$S/fit.py" "$d" nested,value,length,separate,survival 413,103,1709 100
    python -Bu "$S/score.py" "$d" "$d" 100 413,103,1709
done
python -Bu "$S/coherence.py" redset electricity
python -Bu "$S/optional.py" redset electricity
python -Bu "$S/compatibility.py" redset electricity
```

The files under `local/<domain>/` contain the predictors, labels, historical forecasts and checkpoints. The tables under `summaries/` include one file per test and training domain, a separate `_seeds.csv` file, the `_timing.csv` comparison and `coherence_public.csv`. The latter contains the public rows of the supplied `coherence.csv`.

## Checking the results

The following command compares the new point estimates and paired intervals against the supplied tables. It also checks the case counts and prints the main estimates. A nonzero numerical difference warrants a check of the software versions, thread settings and seed-specific estimates.

```bash
python - <<'PY'
import os
from pathlib import Path
import pandas as pd

out = Path(os.environ["S"]) / "summaries"
for d, n in [("redset", 1866), ("electricity", 23232)]:
    tag = f"{d}_{d}_100_413-103-1709.csv"
    keys = ["method", "metric", "ref"]
    a = pd.read_csv(out / tag).set_index(keys).sort_index()
    b = pd.read_csv(Path("reference") / tag).set_index(keys).sort_index()
    assert a.index.equals(b.index) and a.N.eq(n).all()
    cols = ["mean", "diff", "low", "high"]
    print(d, "maximum absolute differences", (a[cols] - b[cols]).abs().max().to_dict())
    print(a.xs(("nested_mix", "history"), level=("method", "ref")).loc[
        ["duration", "gap", "nine"], cols].round(5))
PY
```

| Nested forecast mixed with history | Duration CRPS (hours) | Gap CRPS (percentage points) | Mean simulated reduction across nine settings (% of nominal capacity) |
|---|---:|---:|---:|
| Redset | 0.59805 | 1.46845 | 52.76325 |
| Electricity | 0.75888 | 0.77289 | 48.42492 |

The suffix `_mix` denotes equal weights on the forecast and the historical benchmark before scoring or window choice. Each seed gives a separate score. The main table averages those scores and gives each series equal weight. The column `diff` subtracts the reference from the named method. Lower CRPS and larger simulated reductions are preferable. The intervals use 3,999 paired sets of exponential weights over clusters and common 14-day blocks, conditional on the fitted models. Redset has only three time blocks. The simulated reductions do not establish achievable changes in electricity use or computational cost.

## Optional trajectory comparisons

After the public fits, install the additional dependencies in the active environment.

```bash
python -m pip install chronos-forecasting==2.3.1 transformers==5.16.1 \
    safetensors==0.8.0 einops==0.8.2
```

Follow the [public PathFM instructions](../icml_trajectories/public_reproduction.md) for the pinned model revision, weights, checksums and inference commands. The scripts use all 1,866 Redset cases and a stratified sample of 1,280 Electricity cases. Compare methods within each matched table. Use `nested_three_half` to identify the three-seed result called `nested_mix` above. The public trajectory comparisons need no NHS observations.

## Joint choice of duration, start and whether to act

After the relevant fits and historical forecasts, run the following from the study root. The first command uses the native benchmark tasks. The second uses the two public half-hourly panels. To repeat the third, keep the same directory variable D from the optional PathFM instructions and run both public trajectory comparisons first. Without the final command the supplied matched summaries are unchanged.

~~~bash
python -Bu "$S/budget.py" fev_entsoe_15T fev_solar_with_weather_15T \
    fev_solar_with_weather_1H fev_redset_15T fev_redset_1H
python -Bu "$S/budget.py" electricity redset
python -Bu "$S/budget.py" --paths "$D" electricity redset
~~~

The script loads original checkpoints, creates no fitted models and changes no previous results. Each resolution runs in its own process. Test paths and labels are already scaled by the historical mean. Nominal power times duration is constant for the two choices. At 48 slots there are 45 two-hour starts at 20% and 41 four-hour starts at 10%. We multiply the predicted share of capacity by the corresponding 20 or 10 before selecting the best action. At each cost we decline if the maximum fails to exceed the cost. The program checks every realised reduction by explicitly modifying the observed readings. It also reproduces the compulsory four-hour outcomes, including native and reordered PathFM draws on the matched samples. It writes only aggregate summaries.

The new files end in `_budget_full.csv`, `_budget_acute.csv` or `_budget_matched.csv`. For Redset the matched and full samples are identical. The `_mix` suffix means an equal mixture with history. `value`, `survival`, `separate` and `nested` denote direct prediction, sorted containment probabilities, separate span forecasts and nested span forecasts. Each seed gives a decision, then we average the realised net values over fits. `timing_then_value` first retains the starts with highest predicted peak coverage for each duration. To price an action and resolve ties it uses historical trajectories. The duration-only model provides no start or action values. The clinical `morning` comparison fixes both starts at 08:00 and uses historical trajectories to choose duration and whether to act.

| Metric | Interpretation |
|---|---|
| `two`, `four`, `joint` | Mean net reduction across common activation costs from 0 to 20, respectively for two hours alone, four hours alone and both available. Units are percentage points of the historical mean. |
| `_0`, `_5`, `_10`, `_15`, `_20` | Suffix for a single common cost in the same units. Days with no action contribute zero. |
| `short_c`, `long_c`, `decline_c` | Percentage of cases choosing each action at cost c, with fractional weight over tied starts. |
| `independent_costs` | Mean net reduction over separate uniform costs for each duration. |
| `gain_two`, `gain_four` | Joint choice minus the corresponding single duration rule. |
| `gain_previous`, `gain_site` | Joint choice minus a duration based on performance through day t−2, or minus the best fixed duration for each series in hindsight. For the latter, each weighted replicate reselects that duration. Both rules keep forecast starts and abstention. |
| `four_use` | Check against the original compulsory four-hour capacity fraction, expressed as a percentage of capacity. |

For a `gain_` metric the interval describes that gain within the same method. For `joint`, `joint_0`, `joint_5` and `independent_costs`, `difference` and the intervals subtract the row method from `nested_mix` on identical cases. This direction differs from the earlier score files. We report no paired intervals on native benchmark tasks. For the clinical sample, `gain_previous` uses only earlier test outcomes and an equal mixture of the duration rules when tied. `gain_site` is retrospective. The earlier-day comparison conditions on the observed sequence of past decisions in all replicates.

## Restricted analyses

The following commands document the workflow for an authorised study checkout. They require the clinical preparation code under `results/experiments/clinical_review/checks/`, the private meter panel and roster, forecast indices, case lists and archived Chronos-3 forecasts for both periods. The public archive cannot reconstruct these inputs or the fitted NHS models. In particular, the supplied `electricity_nhs` and `redset_nhs` tables evaluate models fitted on clinical observations and therefore also require restricted inputs.

```bash
python -Bu "$S/data.py"
python -Bu "$S/score.py" history nhs
python -Bu "$S/timing_policy.py" nhs
python -Bu "$S/fit.py" nhs nested,value,length,separate,survival 413,103,1709 100
python -Bu "$S/score.py" nhs nhs 100 413,103,1709
python -Bu "$S/hospital_window.py"
python "$S/hospital_figure.py"
python -Bu "$S/fit.py" nhs nested,value,length,separate 413 10,30
for fraction in 10 30 100
do
    python -Bu "$S/score.py" nhs nhs "$fraction" 413
done
for d in redset electricity
do
    python -Bu "$S/score.py" "$d" nhs 100 413,103,1709
done
python -Bu "$S/coherence.py"
python -Bu "$S/optional.py" nhs
python -Bu "$S/compatibility.py" nhs
python "$S/figures.py"
python "$S/contrasts.py"
```

The NHS split has 23,640 training cases and 21,240 test cases from 77 clinical sites. The scoring script also writes the acute subset. The 10% and 30% runs use nested random subsets of the training labels, with the same historical summaries available. These runs omit the survival model. The [clinical trajectory instructions](../icml_trajectories/reproduction.md) describe the full dependence comparison and the matched PathFM sample of 1,540 site-days. Keep raw inputs, intermediate arrays, forecast batches and fitted models within the approved study environment. After the clinical fits, run `python -Bu "$S/budget.py" nhs` for the full and acute samples. For the matched clinical run, follow the clinical trajectory instructions first and add `--paths "$D"` with the directory containing the original samples folder. The clinical controls import the archived clinical helpers only in the restricted environment.
 
The four-hour example uses 3,043 test profiles from 11 acute hospitals in seven trusts. The script verifies 41 starts per profile by explicitly reducing the readings inside the window. It also checks the span criterion at 80 positive thresholds. The two files `hospital_gaps.csv` and `hospital_choices.csv` contain aggregate results, with equal weight per hospital. The 10% capacity refers to historical mean imports. Full reduction is an observed indicator under the simulated action. The decision rule maximises expected reduction, which includes partial reductions.

## Additional checks

The compatibility script compares the recursion for the smallest probability of a nesting violation with 60 minimum cost transportation problems. With dataset arguments it writes the frequency of a discrepancy above each threshold in the three pairs of adjacent bands, counted once per day if any pair exceeds the threshold. It also reports the mean across adjacent pairs. The optional action script integrates the net benefit over costs between zero and one and checks that mandatory use reproduces the original decision table. Both scripts reuse the fitted models.

The plotting programs create vector PDFs. For the manuscript, run the following command after regenerating all plots. It embeds Type 1 fonts in a separate directory and requires Ghostscript.

~~~bash
bash "$S/embed_figures.sh" "$S/embedded"
~~~

To verify all 476 numbers in the 13 manuscript tables, unpack the separate LaTeX source archive into a directory called `paper` and run `python "$S/check_tables.py" paper`. The script reads only the aggregate CSV files and the two LaTeX files, `main.tex` and `supplements.tex`.
