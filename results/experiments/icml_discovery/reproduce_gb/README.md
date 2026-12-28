# Weekly demand forecasts for Great Britain

These scripts reproduce the Great Britain experiment from public data and a frozen Chronos-2 checkpoint. They use the CPU and run offline once the inputs and packages are local. Keep both scripts and `manifest.json` in the same directory.

## Inputs

* Download [NESO Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data) for 2019 through 2026. Place the eight annual files in one directory and name them `historic_demand_2019.csv` through `historic_demand_2026.csv`. The national demand series (`ND`, MW) comprises 133,774 half hours from 1 January 2019 at 00:00 UTC to 18 August 2026 at 22:30 UTC. Contains NESO open data.
* Place `config.json` and `model.safetensors` from [Chronos-2 revision 29ec376](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c) in a second directory.

The manifest records SHA-256 hashes for the source files, the chronological demand series, the checkpoint and the outputs. A newer CSV is acceptable if the demand series over the original period is identical. If NESO has revised any relevant observations, exact replication requires the archived release.

## Run

Use a clean CPython 3.13 environment. Run these commands from this directory, with the three directory paths set to local locations. The final two commands require no network connection.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements.txt
python forecast.py /path/to/neso /path/to/chronos-2 /path/to/output --require-exact
python protected.py /path/to/output
```

The reference run on Linux used the CPU kernels of the installed PyTorch 2.5.1+cu121 build. It reproduced both original NPZ files byte for byte. `environment.json` records the reference system and versions of the packages needed for CPU execution. The CPU wheel in the installation example has the same PyTorch release but was not tested separately. Different kernels can change forecast values. Omit `--require-exact` to retain such forecasts with a warning. A mismatch in demand, the checkpoint or target arrays always stops the run.

## Dates and forecasts

1. Convert local settlement dates and periods to UTC. Count elapsed half hours from midnight in Europe/London, which allows 46 or 50 settlement periods on days when the clocks change. Average each pair of half hours to obtain mean hourly power. Keep 397 full weeks from Monday 7 January 2019 at 00:00 UTC.
2. Use the first four weeks as context. At each of the next 393 Mondays, pass the preceding 672 hours to Chronos-2. Request 28 quantiles per hour for the next 168 hours at probabilities `(j + 0.5) / 28` for `j = 0, …, 27`. Cross learning is disabled. Sort each set of quantiles and clip negative values to zero.
3. For each completed week, subtract the median forecast from observed demand. Divide each error by the larger of the difference between the 25th and fourth sorted values and 1% of mean demand over the four weeks before that forecast. After 28 completed forecasts, assign the current quantiles at each hour in the rank order of those errors over the previous 28 weeks. Resolve ties in chronological order.
4. Divide the resulting trajectories and observations by mean demand over the 672 hours before issue. The first 52 eligible weeks fit the mixture, and the next 313 weeks test the same weights. The history for each new forecast includes observations from completed test weeks.

| File | First Monday to last Sunday, UTC | Forecast trajectories `h` | Observations `y` |
|---|---|---|---|
| `train.npz` | 19 August 2019 to 16 August 2020 | 52 × 28 × 168 | 52 × 168 |
| `test.npz` | 17 August 2020 to 16 August 2026 | 313 × 28 × 168 | 313 × 168 |

All arrays contain double precision values. The last axis indexes hours. This retrospective comparison assumes that all prior observations were available at issue. The historical files do not establish publication delays, data revisions at issue or the absence of overlap with pretraining.

## Two levels of protection

To impose a total energy limit of two hours at full power in addition to the hourly power limit, run `python protected.py OUTPUT_DIR --budget`. The standard setting leaves the total energy unrestricted. The two settings protect the same 332 constant blocks. Both scripts check the input lengths. The scoring implementation checks the distributions at every hour and enumerates every block for every member of every proposed ensemble.

| Constraint | Original ramp CRPS | Revised ramp CRPS | Relative reduction |
|---|---:|---:|---:|
| Power only | 1.57180 | 1.06338 | 32.35% |
| Power and energy | 1.57180 | 1.04199 | 33.71% |

The mixture assigns the entire weight to two smoothing sweeps in both British experiments. The script computes CRPS from all pairs of members. The uncertainty interval uses 3,999 common exponential weights for successive pairs of test weeks, with one final single week. The point estimate is the average over the 313 forecasts.
