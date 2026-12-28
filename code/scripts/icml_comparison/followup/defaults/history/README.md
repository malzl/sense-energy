# History length under random window sampling

This experiment asks whether the longer history looks more useful during the training period than on later dates. We compare 336 and 2,048 half hours, then 96 and 336 half hours to match the two and seven day histories in the earlier experiments. We score each comparison on identical outcomes before and after fine-tuning.

## Run

Use the replication dependencies with `peft==0.22.0`. The experiment uses `chronos-forecasting==2.3.1`, `transformers==5.16.1` and the same Chronos-2 checkpoint as the other electricity experiments. For a public rerun place this directory under `replication/`, prepare `inputs.py --only uci modern` with the files described in the replication README, then run these commands from this directory. The input loader accepts `UCI_ZIP`, `CHRONOS2_ROOT` and `AUDIT_INPUTS`. The public run uses no restricted records.

```sh
nice -n 15 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider test_history.py
nice -n 15 env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u -B history.py --sources uci
```

In the research workspace, `--sources sense uci` loads the existing local cohorts. Set `--output` to change the results directory. A run uses seed 42 and 1,000 updates by default. The script restricts the PyTorch CUDA allocator to 20 GiB. We scored forecasts in batches of 256. If inference exceeds the available memory, the script halves the inference batch size. Training always uses batches of 32. The library writes the adapter to a temporary directory, which the script removes after the fit.

## Training and evaluation

We used the Chronos-2 library directly with the low rank settings from AutoGluon 1.6.1. We set the learning rate to 0.00001 and used the default rank of eight. We checked that only the 1,206,912 adapter parameters were trainable. The library sampled one univariate series and a random half hour for each example, with replacement. It used the preceding 2,048 slots or all available slots if fewer were available (`min_past=1`). The 63 future half hours entered the native loss except for missing labels. We recorded each origin without changing the random draws and verified the number of examples at each update.

The first later target starts on date D. For training, we supplied the continuous series from seven days before the 16:30 forecast for D − 365 through the end of D − 9, inclusive. These are the boundaries of the earlier chronological comparison. We used all eligible dates within those boundaries, without the spacing restriction needed to form pairs in the earlier experiment.

At evaluation, both models forecast from the same origin. We scored leads 16 through 63 with the discrete CRPS used in the paper. We sorted the nine deciles, assigned each outer decile mass 0.15 and each other decile mass 0.10, then averaged across the 48 outcomes. We scaled each score by 100 divided by the historical series mean. All 336 recent observations, the 15 intervening slots and all 48 scored outcomes had to be present. The longer history may contain missing observations, which the model masks. Requiring all 2,048 slots to be complete would exclude additional cases around clock changes and gaps.

## Comparisons

- **Calendar dates** (`training`, `later`). We issued forecasts at 16:30 on every eligible date in each period. The samples contain 21,966 and 19,950 site days in SENSE and 27,120 and 27,760 customer days in Portugal. Eligibility does not imply the library drew that exact origin. The 2,048 observations supplied at evaluation can extend before the start of the training series or, for the earliest later dates, back into the training period. No later target entered training.
- **Sampled origins** (`sampled`, `matched`). We counted each distinct sampled origin once if it had 2,048 prior slots in the training series. We required an eligible comparison at the same series, weekday and half hour 364 days later. These forecasts can start at any half hour. Their last 48 targets can span two dates. They identify what happened at the origins the library actually presented. The comparison conditions on availability in both years.
- **Exposure at 16:30** (`exact`, `overlap`, `untargeted`). Among calendar dates with 2,048 prior training slots, we separated exact sampled origins, other origins where a training label covered at least one of the 48 outcomes, and origins where the library used none of those outcomes as labels. Even the last group can appear in the history of another training example. These groups do not establish the effect of withholding dates from the fit.

In each case, the longer history gains 100 × (1 − mean long CRPS / mean short CRPS) per cent. The gap equals the gain in the comparison group minus the gain in the base group, in percentage points. A negative gap means a larger estimated benefit in the base group. We report the gap before and after fine-tuning and the change between them. This comparison accounts for pre-existing differences in relative accuracy, but changes in seasonality, observation quality and the relation between past and future demand can also affect the estimates.

The 95% intervals use 3,999 draws of independent exponential weights for trusts or customers and 14-day periods. Each draw uses the same weights across histories and models. For sampled origins and their later matches, the calendar weights also match across the two years. The intervals condition on the fitted models and the windows sampled in training.

## Files

Each run produces `sampling.csv` with counts of draws, missing labels and exposure, `estimates.csv` with scores and gains, and `gaps.csv` with the contrasts. The full context count refers to the number of slots before the split, including missing values. The local `scores.npz` contains the training origin trace and per-case scores with shape (case, model, history). The model order is pretrained then fine-tuned. History lengths are 96, 336 and 2,048. Keep the SENSE file in the restricted workspace.
