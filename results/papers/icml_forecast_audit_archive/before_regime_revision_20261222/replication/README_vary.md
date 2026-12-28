# Issue times in a stream of random windows

This sensitivity analysis tests how much information about the assigned issue time survives one or two passes when we draw 90% of the examples afresh on each pass.

## Replication

Use the environment and local inputs described in README.md. Only the Portuguese electricity archive and Chronos-Bolt Tiny are required. Run the following commands in the replication directory. The two tests run on CPU with synthetic data. Training uses the first GPU and sets a 7 GiB limit for the PyTorch allocator.

```bash
export CUDA_VISIBLE_DEVICES=0
export AUDIT_OUTPUTS="$PWD/outputs/vary"
python -m pytest -q vary_test.py
python vary.py train
python vary.py collect
```

The six fits use the three supplied Portuguese assignment vectors in `vary_registers/`. Each vector is independent of the model seed and is shared between the two schedules in a draw. The script prints the SHA-256 digest of each vector. To create independent assignments, set `VARY_REGISTERS` to a new directory, set `AUDIT_OUTPUTS` to a separate destination and run `python vary.py fresh` before training. The script refuses to replace existing vectors.

## Sampling and loss

1. For each draw, select 80% of the original date pairs for training. Each sign assigns one of the two dates to the earlier issue time and the other to the later issue time. The remaining 20% contribute to the withheld comparison only.
2. For every assigned date, draw nine complete windows of 399 half hours uniformly with replacement from records that end before the earliest history used for evaluation. These windows can start at any half hour. Draw them anew on each pass. Each example predicts its own final 48 observations.
3. For each date, draw a length uniformly from 96 to 336 inclusive. The first part of the context contains this many observations up to 15 half hours before the target starts. Add observations up to the sampled issue time. For the earlier task, sample a gap of 8 to 15 half hours before the target. For the later task, sample 0 to 7 half hours. Both draws are uniform over the integers. Thus a context contains 96 to 351 actual observations.
4. In the fixed schedule, override these draws on selected dates only. Use all 336 observations up to 16:30 and a gap of either 15 or zero half hours, which corresponds to 16:30 or midnight. In the variable schedule, draw lengths and gaps afresh on each pass, also on the selected dates. The assignment to the earlier or later range stays fixed. The two schedules share training dates, assignments, background windows, model seed and minibatch order.
5. Fit Chronos-Bolt Tiny in batches of 64 pairs. Scale each loss by the inverse of the population standard deviation of the initial context up to 15 half hours before the target, with a floor of 0.0001 on the standard deviation. This scale stays the same if the two assignments are exchanged. The model predicts at the requested offsets. Neither unobserved values in the gap nor future outcomes enter the context.
6. After each pass, evaluate every selected date at 16:30 and midnight with 336 and 351 observed half hours, respectively. These evaluations measure transfer from the assigned time range to the fixed endpoints in the variable schedule. A pass denotes one exposure to every assigned date. Each pass samples the historical archive with replacement.

## Aggregate results

Run `python vary_summary.py` to check the arithmetic and summarise the published table without the training records. Run `python vary_summary.py "$AUDIT_OUTPUTS/vary.csv"` after replication to summarise the new public fits.

The output `vary.csv` can be compared with the Portuguese rows (`uci`) in `tables/vary.csv`. The latter also contains aggregate results for England. The assigned pairs, per pass, contribute 1,920 of 19,200 examples in Portugal and 1,424 of 14,240 in England. Models and training records from England are excluded from this replication.

In the table, `correct` counts strictly positive contrasts, `ties` counts zeros and `recovered` is the percentage of all pairs with a positive contrast. The mean signed contrast is `mean`. The expected score for an independent assignment is `independent`. The percentage improvement over independent assignment is `advantage`. The random walk maximum and cutoff are `maximum` and `threshold`. The lower bound is `cert` in CRPS points and `relative` as a percentage of the independent score. The column `p` gives the unadjusted one-sided random walk tail probability. For this separate descriptive sensitivity analysis, use the same per-comparison threshold of 0.05/512 as in the main experiment. The draws reuse many dates. Report the range or mean across draws and do not pool them as independent observations.
