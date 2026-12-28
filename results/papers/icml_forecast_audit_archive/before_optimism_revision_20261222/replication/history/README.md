# History length under random window sampling

This experiment compares forecasts with 336 and 2,048 half hours of history for 80 electricity customers in Portugal. The second comparison uses 96 and 336 half hours, which correspond to two and seven days. The script scores identical outcomes before and after fine-tuning Chronos-2. It requires only public data.

## Reproduce the comparison

Run these commands from the parent replication directory after the [environment setup](../README.md#environment). The five CPU tests use synthetic observations and a small randomly initialised model. They check that the recorded origins match the original sampler, identify observations used as targets, verify the discrete CRPS, compare forecasts with the public prediction interface and test the inference batch size.

```bash
python -m pip install peft==0.22.0
nice -n 15 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider history/test_history.py
```

The full experiment requires one CUDA device with bfloat16 support. The first command downloads and verifies the Portuguese series and model weights. Omit `--download` for local inputs. The script uses the paths in `inputs.py`, including `UCI_ZIP` and `CHRONOS2_ROOT`.

```bash
python -B inputs.py --download --only uci modern
nice -n 15 env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u -B history/history.py --sources uci
```

The script uses seed 42, 1,000 updates and 32 examples per update. It limits the CUDA allocator to 20 GiB. We scored forecasts in batches of 256. If inference exceeds available memory, the script halves the inference batch size. The training batch size stays fixed. To repeat a run, select a new directory with `--output` or `AUDIT_OUTPUTS`.

## Sampling and scoring

The script calls `Chronos2Pipeline.fit` in version 2.3.1 of `chronos-forecasting`. It uses rank eight for low rank adaptation and a learning rate of 0.00001. The library samples a customer and a half hour with replacement. Each example uses up to 2,048 preceding slots, with a minimum of one. The loss covers the next 63 half hours and excludes missing labels. The script records the origin from each draw without changing the order of the examples.

The first later target starts on 1 January 2014. The training series begins seven days before the 16:30 forecast for 1 January 2013 and ends after the final half hour of 23 December 2013. Both models predict from the same origin. The discrete CRPS uses leads 16 through 63 and the same nine deciles and historical scale as the other electricity experiments. Each eligible case requires a complete seven day history and all 63 subsequent observations. The model masks missing values earlier in the longer history.

## Outputs

The default directory is `outputs/history/uci_42_1000/`. The file `sampling.csv` counts sampled origins, history lengths and missing labels. The file `estimates.csv` reports scores and percentage reductions in CRPS for each comparison. The following rows identify the observations behind each estimate.

| Rows | Selection |
|---|---|
| `training`, `later` | All eligible forecasts at 16:30 in the two periods. Inclusion in the training period does not imply the library drew that exact origin. |
| `sampled`, `matched` | Distinct sampled origins at any half hour with 2,048 available prior slots, paired with the same customer, weekday and time 364 days later. Both windows must meet the completeness criterion. |
| `exact`, `overlap`, `untargeted` | Training period forecasts at 16:30 with 2,048 prior slots. The library drew the exact origin, covered some or all of the 48 outcomes at another origin, or used none as training labels, respectively. Observations in the last group can still appear in another history. |

The file `gaps.csv` subtracts the gain in the base group from the gain in the comparison group. It reports both gaps and the change after fine-tuning in percentage points. Periods can differ in demand patterns and data availability. The 95% intervals condition on the fits and sampled windows. They use 3,999 draws of exponential weights for customers and 14-day periods. Both histories and models share the weights. Sampled origins and their later matches also share calendar weights.

The local file `scores.npz` contains the sampled origins and scores by case, model and history. The model order is pretrained then fine-tuned. History lengths are 96, 336 and 2,048.
