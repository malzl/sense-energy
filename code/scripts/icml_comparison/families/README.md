# Forecast updates after fine-tuning TimesFM 3.0 and T0 gamma

The question and training choices are in [PLAN.md](PLAN.md). This is an extension of the experiments in ../transfer_views, which supply the folds, labels and uncertainty calculations. The scripts use private earlier and later windows. Only aggregate outputs belong in the research note.

## Reproduction on a licensed machine

Use the repository Python environment with PyTorch 2.5.1, CUDA 12.1, timesfm 3.0.1 and tfc-t0 0.6.1 with the PyTorch extras. All model calls are offline. The paths in models.py specify the local snapshots. The source weights are [Google TimesFM 3.0](https://huggingface.co/google/timesfm-3.0-pytorch) and [The Forecasting Company T0 gamma](https://huggingface.co/theforecastingcompany/t0-gamma). The code uses the native univariate forecasts with the default optional adjustments off. Both models predict nine deciles for evaluation. For T0 gamma the code takes these deciles from 21 quantiles. The forecasts use a different group for each series.

Run the commands below from this directory with the environment activated. Set the project paths as for the other transfer experiments. The process needs access to its own model cache. Each fit program requires one visible GPU. The indicated devices refer to the current machine. Select a free device with at least 20 GB for TimesFM 3.0 and one with at least 11 GB free for T0 gamma. The allocator in models.py caps use at 52% of the device for TimesFM and 26% for T0.

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077
nice -n 5 python test_methods.py
nice -n 5 env CUDA_VISIBLE_DEVICES=1 python -Bu fit.py t3
nice -n 5 env CUDA_VISIBLE_DEVICES=0 python -Bu fit.py t0
nice -n 5 python -Bu precision.py
nice -n 5 python -Bu report.py
nice -n 5 python -Bu validate.py
```

The two fit commands can run independently. Specify --datasets, --reps and --folds to run a subset. Each program skips complete fold files in results/experiments/icml_comparison/families. Keep these files private and use a separate directory if you change the experiment. No fitted weights are written to disk. The precision check draws 128 earlier records per dataset without replacement using a fixed seed and compares the initial scores with independent CPU forecasts from the public interfaces. The native CPU path uses float32. GPU training and scoring use bfloat16 autocast with float32 model weights. Score arithmetic uses float32 on the GPU. The independent CPU calculation uses float64.

## Differentiation and score checks

TimesFM 3.0 exposes a forward pass inside an inference function. The program differentiates the same operations. With the original running standard deviation the derivative can be nonfinite on constant patches. The initial attempt stopped on a nonfinite score before the first completed TimesFM fit. The local process uses zero as a subgradient at zero spread and a safe denominator for empty patches. This preserves the inference calculation. The checks compare values with the original routine on ordinary, constant and masked patches and derivatives away from zero. The T0 program supplies the known context boundary directly to the patcher. This avoids reading a device value on the host. The forecast checks cover native horizons of 63 and 48, isolation of batch elements, the update and the reset of weights. The tests in test_methods.py also compare the fast CRPS calculation with the direct weighted sum of absolute differences.

For the initial weights and checkpoints after 1, 2, 4, 8 and 16 epochs, the earlier scores include the examples used to train, to select the epoch and to evaluate that fit. Only the evaluation portion contributes to the withheld estimate. Only validation scores determine the selected checkpoint. The later records are evaluated with the initial and selected forecasts. The later estimates take the mean of forecast scores over the five folds, without combining predictions. For estimation, report.py applies the same paired draws to both training schedules. In the aggregate CSV, t3 denotes TimesFM 3.0, t0 denotes T0 gamma, uci denotes Portugal, selected denotes selection by the mean at both times and early_selection denotes a sensitivity check with selection at 16:30 only. The latter uses earlier scores and adds no training.

The column gap_pp is the percentage reduction in CRPS on withheld records minus the percentage reduction on training records. The column difference measures the corresponding difference of reductions in units of scaled CRPS. In rows marked contrast the first two statistics use fixed minus alternating. For later dates a positive contrast means lower CRPS after alternating the times. The joint contrast compares the fixed forecast at 16:30 with the alternating forecast at midnight. The forecasts then differ in both training and inputs. It cannot measure the value of the observations in isolation.

A secondary comparison marked shared applies the epoch that minimises mean validation CRPS over both schedules and both issue times within each fold. This keeps the number of epochs the same and uses only saved scores. The main validation analysis chooses the epoch separately for each schedule. A separate figure uses the common checkpoints from the existing Chronos-Bolt Tiny experiment and both new families. The training schedule that alternates times for each target differs from the earlier manuscript comparison that permanently assigned a single issue time to each date.

The optional script efficient.py recomputes activations for part of the TimesFM run on a shared device. It checks all training losses, earlier scores, the selected checkpoint and all later scores from one complete reference fit before processing separate folds. Its verification fit is discarded. The standard program fit.py can reproduce all folds on its own. Run figures.py after report.py to compare the aggregate results with the existing Chronos-Bolt Tiny results in icml_forecast_transfer_tests. Compile families.tex twice with pdflatex.
