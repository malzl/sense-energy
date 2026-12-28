# Descriptive comparisons of released forecasts

Run `python released.py` from this directory with NumPy and pandas. The calculation uses only aggregate tables. It needs no network access, observations, weights or GPU. These examples were selected after inspection. Neither identifies which records entered pretraining.

## Submitted scores on fev-bench

`tables/released_benchmark.csv` contains scaled quantile loss (SQL) per task from the [public submissions](https://github.com/autogluon/fev/tree/6bd73527501b18701b3410dde9064b0e10e96375/benchmarks/fev_bench/results). To check the table against an existing clone of [fev](https://github.com/autogluon/fev), run the following commands with `FEV` set to the clone directory.

```bash
git -C "$FEV" archive --format=tar.gz 6bd73527501b18701b3410dde9064b0e10e96375 benchmarks/fev_bench/results > fev.tar.gz
python released.py --fev fev.tar.gz
```

The script compares the original submissions before imputation. It uses the [overlap declaration for TimesFM 2.5](https://github.com/autogluon/fev/blob/6bd73527501b18701b3410dde9064b0e10e96375/models/timesfm-2.5/model.py) at each dataset frequency. The ten flagged tasks include the ten-minute KDD task. The half-hourly task has no such flag. The other two models declare no overlap. Task definitions agree on the fields checked in `from_fev`. All 100 reported dataset fingerprints differ between TimesFM 2.5 and 3. All 100 match between TimesFM 2.5 and Chronos-2. The former pair reports fev versions 0.8.0 and 0.9.0 respectively.

The percentage reduction equals 100 times one minus the geometric mean of the task ratios of SQL for TimesFM 2.5 relative to each comparator. Against TimesFM 3 this gives 36.87% on ten flagged tasks and −10.57% on the remaining 90. Omitting KDD and ProEnFo reduces the first estimate to 3.85% across six tasks. The intervals use 4,999 draws of exponential weights shared within 34 source families. They show sensitivity to source composition and exclude uncertainty from model selection.

## Wind power at one KDD farm

`tables/released_wind.csv` gives counts and sums of losses by model, representation and forecast origin. `tables/released_wins.csv` counts turbines for which repetition reduces total loss. The script divides total losses by the number of complete target slots and compares forecasts on the same slots. Intervals use 9,999 draws of exponential weights for five blocks of two consecutive origins each. All turbines share the same block weights.

We use the final ten 48-hour windows of the half-hourly task, starting at 23:30 on 12 August 2020 in the file. Of 128,640 half hours at 134 turbines, 127,933 contain all three ten-minute observations. The native forecast uses the last 768 half hours to predict 96 steps. Repetition uses the same readings three times each and requests 288 steps. This changes both sequence length and forecast horizon in steps. The additional ten-minute comparison uses the original finer readings. We fill missing inputs with the latest available value or zero before the first observation.

We average corresponding deciles within triples, which assumes a common rank for the half-hourly distribution. The discrete CRPS calculation assigns probability 0.15 to each outer decile and 0.10 to each interior decile. MAE uses the average of the three predicted medians and requires no joint distribution. Both scores use the original active power units.

### Optional reproduction from the public inputs

Use a separate Python 3.11 environment. The original run used NumPy 2.1.3, pandas 2.3.3, PyArrow 24.0.0, PyTorch 2.6.0 with CUDA 12.4, timesfm 3.0.1, huggingface_hub 1.21.0 and safetensors 0.8.0. The timesfm package includes both interfaces. The following commands populate the standard Hugging Face cache from the pinned [wind data](https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc/kdd_cup_2022), [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch/tree/1d952420fba87f3c6dee4f240de0f1a0fbc790e3) and [TimesFM 3](https://huggingface.co/google/timesfm-3.0-pytorch/tree/297aa8f81ab7e152fa70c00de64e2da596d50572) repositories. Skip downloads for files already cached.

```bash
hf download autogluon/fev_datasets kdd_cup_2022/10T/train-00000-of-00001.parquet kdd_cup_2022/30T/train-00000-of-00001.parquet --repo-type dataset --revision d3e7e720f4158eab03ebcb021f1cce779cd92acc
python released_kdd.py
hf download google/timesfm-2.5-200m-pytorch config.json model.safetensors --revision 1d952420fba87f3c6dee4f240de0f1a0fbc790e3
hf download google/timesfm-3.0-pytorch config.json model.safetensors --revision 297aa8f81ab7e152fa70c00de64e2da596d50572
CUDA_VISIBLE_DEVICES=0 python released_kdd.py --inference
```

Use `--hub PATH` to specify another cache root. The default run checks input alignment and case counts on CPU. The optional inference run recomputes scores and turbine counts locally and compares them with the archived tables. Numerical results can vary with hardware and library versions.

## Repetition after the release of TimesFM 2.5

Google [announced TimesFM 2.5 on 15 September 2025](https://github.com/google-research/timesfm#update---sept-15-2025). The [checkpoint history](https://huggingface.co/google/timesfm-2.5-200m-pytorch/commits/main) records a model refresh on 1 October and the pinned revision on 2 October 2025. All histories and targets in the controls follow the pinned revision. This time restriction rules out direct training of that checkpoint on later readings. It says nothing about earlier data from the same series. TimesFM 3 provides a comparison on the same cases without that temporal guarantee.

We apply the KDD protocol with 768 half hours of input, 96 half hours of targets and the same forecast settings and score calculation. Target windows start at 23:30 every two days and do not overlap. Their histories can overlap. The SENSE panel uses local time and omits entire windows, including histories, that touch a clock change. In the available sample we carry the latest observation forward for missing inputs and evaluate only observed targets. A second sample requires every input and target. Both representations receive exactly the same observations. We average over scored half hours. The scores use either kWh per half hour or percentages of the historical mean for each site. This fixed scale matches the other electricity experiments. It gives more relative weight to smaller sites than a comparison in kWh does.

The public control uses the WIND column in [NESO Historic GB Generation Mix](https://www.neso.energy/data-portal/historic-generation-mix/historic_gb_generation_mix), in MW. It represents one aggregate series in Great Britain. We sort the local extract by UTC timestamp and select all complete windows between 3 October 2025 and 5 September 2026 at 21:00 UTC. The [source](https://www.neso.energy/data-portal/historic-generation-mix) can undergo revisions. The SHA-256 digest of the selected WIND values as little-endian 32-bit floats is `076e305f26234d043525e7d0c3e9c8468cde33cc3b5ccdec6aad1e9ea9b68588`.

The table `tables/released_control.csv` gives the percentage reduction in error with repetition. The 95% intervals use 3,999 draws of common exponential weights shared within trusts and calendar periods of 14 or 28 days. Wind has one group, so only calendar weights affect the ratio. These intervals describe variation conditional on the fitted models and selected panels.

Run `python released_control.py` to verify the reductions from aggregate scores. To check a local copy of the NESO CSV, add `--wind PATH`. To recompute wind forecasts with the models above, run `CUDA_VISIBLE_DEVICES=0 python released_control.py --wind PATH --inference`. The two CPU tests in `released_control_test.py` use artificial inputs. Reproduction of the clinical forecasts requires separate access to the licensed readings.
