#!/usr/bin/env bash
# Run from this directory after the input checks in README.md.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1

# Fixed assignments. Run each model on both public datasets.
python allocation.py --sources uci noaa --models tiny --seeds 342 --design scale history issue --randomise --epochs 0 1 4 16 32 64
python allocation.py --sources uci noaa --models mini --seeds 594 --design scale history issue --randomise --epochs 0 1 4 16 32 64

# Alternate the assignment each epoch. Then use an independent fixed assignment.
python allocation.py --sources uci noaa --models tiny --seeds 342 --design scale history issue --rotate --epochs 0 1 4 16 32 64
python allocation.py --sources uci noaa --models tiny --seeds 342 --design scale --epochs 0 1 4 16 32 64

# Add nine background pairs per audit pair in Portugal.
python allocation.py --sources uci --models tiny --seeds 1132 --design scale --randomise --background --epochs 0 1 4 16

# Compare the two schedules on earlier training pairs and a later forecast period.
python allocation.py --sources uci --models tiny --seeds 718 --design issue scale --forward --randomise --epochs 0 4 16 64
python allocation.py --sources uci --models tiny --seeds 718 --design issue scale --forward --rotate --epochs 0 4 16 64

# Identical initial assignments under alternation, and a second fixed comparison.
python allocation.py --sources uci --models tiny --seeds 718 --design issue scale --forward --rotate --randomise --epochs 0 4 16 64
python allocation.py --sources uci --models tiny --seeds 718 --design issue --forward --epochs 0 4 16 64

# Keep 240 pairs balanced and give both dates of the other 960 pairs the same issue time.
python allocation.py --sources uci --models tiny --seeds 718 --design issue --forward --randomise --skew early --epochs 0 4 16 64
python allocation.py --sources uci --models tiny --seeds 718 --design issue --forward --randomise --skew late --epochs 0 4 16 64

# Hold out one of five disjoint groups of earlier pairs for each run.
python allocation.py --sources uci --models tiny --seeds 840 841 842 843 844 --design issue --forward --randomise --skew early --folds --epochs 16

# Point forecasts on CPU.
python ttm_scale.py

# Match the date-specific training divisor across tasks.
python allocation.py --sources uci noaa --models tiny --seeds 342 --design history issue --randomise --shared-weight --epochs 0 4 16
python allocation.py --sources uci noaa --models mini --seeds 594 --design history issue --randomise --shared-weight --epochs 0 4 16

# Save the intermediate checkpoints of the full balanced fit and each matched fold.
python allocation.py --sources uci --models tiny --seeds 718 --design issue --forward --randomise --mix 50 --epochs 1 2 4 8 16
for share in 10 30 50 70 90
do
  python allocation.py --sources uci --models tiny --seeds 840 841 842 843 844 --design issue --forward --randomise --folds --mix "$share" --epochs 1 2 4 8 16
done
python bridge.py

# Sample new historical windows at every pass. Only aggregate results go into the paper.
python vary.py train
python vary.py collect

# Count series with the same direction of distortion at the two higher shares.
python site_counts.py

# Fivefold comparison with and without newly drawn historical windows.
python vary_fold.py
python vary_fold_scores.py
python vary_fold_verify.py

# One balanced fit per learning rate, then five matched refits with 70% early.
python modern.py --seeds 718 --shares 50 --rates 6 5
python modern.py --seeds 840 841 842 843 844 --shares 70 --rates 6 5
python modern_summary.py
python clipping_test.py

# Check the archived prediction before repeating the training comparisons.
python refit_study.py verify
for stage in base history seeds repeat
do
  python refit_study.py "$stage"
done
python refit_scores.py
