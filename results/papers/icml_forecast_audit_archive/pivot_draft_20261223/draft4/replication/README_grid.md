# Learning rates, epochs and forecast origins

The separate sensitivity analysis uses a common budget across models. Choose a new output directory for a fresh run. The public training script accepts the Portuguese series. It reads no clinical records. To regenerate the aggregate table and browse both datasets from the supplied aggregate files, run the following from the replication directory.

```bash
nice -n 15 python -B grid_table.py
nice -n 15 python -B grid_view.py --output forecast_updates.html
nice -n 15 python -B -m pytest -q -p no:cacheprovider test_update_grid.py test_grid_tables.py
```

Open `forecast_updates.html` in a browser. The file needs no connection. It presents both origins on common dates and the later estimates for the selected checkpoints. The tests check the time indices for each schedule, reproduce CRPS by direct expectation over a discrete distribution, verify the rotation of the five groups and check the validation choices.

To repeat all public fits after setting up the inputs and packages below, use

```bash
export AUDIT_OUTPUTS="$PWD/outputs"
CUDA_VISIBLE_DEVICES=0 nice -n 15 python -B update_grid.py
nice -n 15 python -B grid_summary.py
nice -n 15 python -B grid_policy.py
```

This runs 2,800 public fits. A shorter example uses `--models bolt_tiny --schedules early sampled --decays flat` on the training command and `--partial` on the summary command. An interrupted run resumes at the first incomplete file. A file covers four rates for one fold. For two GPUs, run `--models c2 c2_lora` on one and `--models bolt_tiny bolt_mini ttm linear patch` on the other with the same output directory. Set `CUDA_VISIBLE_DEVICES` separately. The scripts use one visible GPU, AdamW, bfloat16 for supported operations and full precision for the parameters. Small numerical differences across devices can change a choice when validation scores are close.

At fixed origins we used 16:30, midnight and early shares of 10%, 30%, 50%, 70% and 90%. Every pair of dates starts with one forecast of each kind. To change the share, we assign both dates to the more frequent time in the required fraction of pairs within each group. Those assignments stay fixed through training. The varied schedule keeps the groups at 70% and 30%, then draws one of eight half hours from 16:30 to 20:00 or 20:30 to midnight at each epoch. Both windows include their endpoints. Histories start at the same position in the record. These eight schedules score the 48 target readings. The other two score 63 readings either from 16:30 or from a new origin chosen uniformly from positions 0 to 336 of the record at every epoch. This sampler differs from the AutoGluon procedure used for the sampled windows of Chronos-Bolt Tiny in Table 5.

- [Fixed settings](tables/grid_fixed.csv) give the reductions in CRPS at midnight on training and held-out records, their difference, conditional intervals and the mean validation loss. A rate and epoch of zero mark the common initialisation. The number of complete folds is shown for every setting.
- [Choices within schedules](tables/grid_folds.csv) give the validation minimum for every fold with each learning rate profile. The initial weights can win for pretrained models. The linear and PatchTST models start from random weights and require at least one epoch.
- [Selected estimates](tables/grid_selected.csv) report training, held-out and later results with intervals. Only the selected checkpoint in each fold enters the later comparison. The first two estimates use losses averaged within each target over the three training fits and the single held-out fit, respectively. On later dates we average losses across all five fits.
- [Training for midnight](tables/grid_policy.csv) compares updating the existing model with training a separate midnight model. The common reference is the model trained at 16:30 and used at 16:30 on exactly the same later dates. The columns `same` and `combined` give percentage reductions. The additional benefit in percentage points is `extra`. The column `at_midnight` gives the percentage reduction relative to the original model used at midnight.
- [Differences between schedules](tables/grid_contrasts.csv) subtract the second estimate from the first with common resampling weights. The two quantities are the change in the gap and the change in the benefit on later records.
- [Choices across schedules](tables/grid_choices.csv) and [their results](tables/grid_optima.csv) also let validation choose the origin schedule and learning rate profile within each fold and model. This additional comparison uses the saved losses from the same five groups.

In these files the gap is the held-out benefit minus the in-sample benefit, in percentage points. The paper and the interactive page report the bias instead. It is in `practice/tables/factors_grid.csv.gz` for every setting and in `practice/tables/factors.csv` for the selected checkpoints. A reversal requires opposite signs. The validation checks and training budgets differ from those in the main experiment. These analyses share targets and serve as sensitivity checks. Counts of settings describe this grid and do not estimate the frequency of reversals in practice.

