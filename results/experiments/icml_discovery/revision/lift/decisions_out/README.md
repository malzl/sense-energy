# Peak reductions from weekly schedules

This supplementary comparison reuses the fitted rank distributions and PathFM forecasts. It requires the companion `controls` directory and the reference tables in [reweight_out](../reweight_out/README.md). From `lift`, set WORK to the private directory from the transfer instructions and SAMPLES to the PathFM directory. Set SITE_DATA to the authorized clinical archive if available. Each command writes aggregate tables only.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for panel in ontario brazil; do
    python -B decisions.py --data "$WORK/$panel" --contexts "$WORK/$panel" \
        --paths "$SAMPLES" --reweight reweight_out --output decisions_out "$panel"
done
python -B decisions.py --data "$SITE_DATA" --paths "$SAMPLES" --reweight reweight_out --output decisions_out sites
~~~

Before each 168 hour week, choose one discharge block. The two options are 20% of mean demand over the preceding 672 hours for two consecutive hours or 10% for four consecutive hours. Each block must fit within the week. This gives 167 starts for two hours and 165 starts for four hours. The weekly decision maximizes the expected reduction in peak demand over 112 trajectories. For ties within 1e-12, the rule gives priority to the shorter block and then to the earliest start.

`native` uses the PathFM draws after truncation at zero. `joint` adjusts capacity and ramp with the constrained reconstruction. `affine` uses the same feasible targets with the scale and shift from the joint experiment. `resample` selects complete members at the recalibrated capacity ranks, as in the original comparison. `fixed` uses the block with the greatest historical mean reduction for that series during estimation. A series absent from estimation uses the pooled block, with equal weight per series. `oracle` selects the best block after observing that week. All realized reductions follow directly from the same demand series and discharge assumptions. They describe a simulation.

`reweight` retains all original trajectories and fits one probability per trajectory with `reweight.fit`. The two targets are the separately recalibrated capacity and ramp distributions before the adjustment for feasibility. Each candidate block receives the sum of its simulated reductions multiplied by these fitted probabilities. Only the original forecasts and the calibration functions from the estimation period enter the fit. The program checks seven fit diagnostics and all ten mean scores in the reference tables within an absolute tolerance of 1e-8. Omit `--reweight reweight_out` to reproduce the other rows in isolation.

The program compares all 332 reductions on every matched member before and after the joint correction and checks each selected block by direct subtraction from observed demand. The reported gain, gap and gain differences are percentages of mean demand over the preceding 672 hours. The share of the oracle is a ratio of weighted mean reductions. The raw count `n_changed` records switches relative to native PathFM in the schedule tables or the stated reference in paired tables. The corresponding percentage gives equal weight to each test series and each available week within series. The 95% intervals use 3,999 paired multiplier draws with common weights by calendar block and region or trust. The two columns `win_pct` and `loss_pct` compare realized reductions, with a tolerance of 1e-12 before multiplication by 100. A change to a schedule can leave its realized reduction unchanged. The paired tables report `gain_diff` as the mean realized reduction for the method minus that of the reference. The value in `absolute_diff` is the weighted mean of the absolute differences for individual weeks.
