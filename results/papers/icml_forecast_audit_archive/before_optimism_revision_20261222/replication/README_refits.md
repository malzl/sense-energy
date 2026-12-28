# Predictions and variation across fitted models

The main issue time results were available when we chose the history comparison. The prediction file records the separate calculation for history length before its matched refits. It contains aggregate forecasts, the comparison to test, hashes of the assignment files, and the time recorded locally. The digest checks file integrity. It cannot independently verify the time. Reuse of the same observations across analyses limits the interpretation.

## Verify the record and reproduce the calculations

Use the environment in README.md. All commands here run in the replication directory. The checks use the CPU.

```bash
sha256sum -c history_prediction_sha256.txt
python refit_study.py verify
python -m pytest -q refit_test.py
```

The public files contain 24 new Portuguese assignment vectors and the original issue time assignment. The verify command compares each of these files with its digest in the prediction record. No clinical assignment vectors are included. The tests reconstruct the prediction from the four recorded means, compare it with the original scores and check that all original fits agree with the earlier issue time table.

## Refit the public experiment

Use the original inputs and model revision from README.md. The commands below run at the end of `run_public.sh`. The two issue time analyses also need the outputs of the original balanced and fivefold fits at 70% in the same output directory. Set `AUDIT_OUTPUTS` to an empty directory before a new public run. The scripts skip a saved fit if it already contains scores through 16 passes and has the expected assignments.

```bash
export CUDA_VISIBLE_DEVICES=0
python refit_study.py base
python refit_study.py history
python refit_scores.py --stages history
python refit_study.py seeds
python refit_study.py repeat
python refit_scores.py
```

These commands train 32 additional Chronos-Bolt Tiny models on the Portuguese data. The training code uses the same batch size, learning rate, gradient clipping, mixed precision and 7 GiB limit for the PyTorch allocator as the original issue time experiment. Each training run supplies scores at 1, 2, 4, 8 and 16 passes. The supplied assignment vectors came from independent fair bits and do not depend on optimisation seeds. The seed values below identify runs. As in the original code, each stream uses its own offset or seed sequence.

## History length

A record contains 399 half hours. The last 48 form the target, preceded by a gap of 15. The short and long inputs are positions 240 to 335 and 0 to 335, with zero indexing. Both tasks use the same forecast origin, target and divisor for a given date. The divisor is the population standard deviation of positions 240 to 335, with a minimum of 0.0001. The model still normalises each input internally.

One balanced full fit uses seed 6100 and a fresh set of signs. Divide all pairs into five groups with split seed 411089. Use model seeds 6101 through 6105 for five refits per share. For each fold, the two fits share the assignments, withheld group, optimisation seed and order of examples. At 70%, a random 40% of retained pairs receive two short histories. A third forward call evaluates the extra short inputs and can change dropout masks across shares. We summarise the five evaluations of each task on each date by training status. The reused score is the mean over the four fits that saw the date. The withheld score comes from the fit that omitted it.

The file `study_history.csv` retains both shares and all five pass counts. A percentage gain compares seven days against two days. The predicted distortion is the gain at balance minus the predicted gain at 70% short histories. Positive distortion means reuse understates the benefit of a longer input. The first outcome is the distortion at 70% for Portugal after 16 passes, with a signed error equal to measured minus recorded distortion. Secondary comparisons cover the other checkpoints, SENSE, the reused gain and change from balance. Intervals use the same group and calendar weights as in `bridge.py`.

The columns beginning with `recorded` refer to the unchanged forecast in the prediction file. The column `shift` repeats the prediction with the newly fitted model. The two can differ across computing environments. The original issue time routines use the internal labels `early` and `midnight` for the mean scores of the first and second task. In this history experiment they refer to the short and long histories.

## Repeated fits at the two issue times

The file `study_seeds.csv` reports predictions from seven balanced fits per panel at each pass count and training share. The original uses seed 718. For the next three fits, keep the same signs and use seeds 6201 through 6203. For the final three, draw new signs and reuse those three optimisation seeds. The last six fits form three pairs with a common seed.

The file `study_repeat.csv` contains the original fivefold estimate and three additional estimates per panel at 70% early issue times. The repeats use split seeds 411090 to 411092 and model seeds 6310 to 6314, 6320 to 6324 and 6330 to 6334. Each changes the fold partition, signs, selection of pairs assigned two early examples and optimisation randomness together. The averages within dates always precede the calculation of percentage gains. The observed ranges over these runs give a sensitivity analysis. The runs share the same historical data and do not give independent samples of new panels.

The report scripts use the aggregate tables under `tables/`. Only the public rows can be reproduced from the supplied inputs. The clinical data require separate access.
