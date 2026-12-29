#!/usr/bin/env bash
# One card, one job at a time: the repeated fits of study O in the order given below. Finished fits are skipped, so the
# guard may stop and restart this script. Usage: queue.sh <card> <part>   (parts: small = Bolt and T0, large = TimesFM 3.0)
here=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="nice -n 5 $here/../../../../.venv/bin/python -Bu $here/keep.py"
run() { echo "=== $(date -u +%FT%TZ) $*"; $py "$@" || echo "FAILED $* ($?)"; }
case $2 in
  small)
    run domains/bolt.py
    for s in "families/fit.py t0 --datasets sense uci" "domains/cross.py t0" "domains/weekly.py t0" "domains/cloud.py t0"; do run $s; done ;;
  large)
    for s in "families/fit.py t3 --datasets sense uci" "domains/cross.py t3" "domains/weekly.py t3" "domains/cloud.py t3"; do run $s; done ;;
esac
# then one half of the main experiment on electricity (keep_main.py), the other half on the other card
echo "=== $(date -u +%FT%TZ) main experiment, part $([ $2 = small ] && echo 0 || echo 1)"
(cd $here && nice -n 5 $here/../../../../.venv/bin/python -Bu keep_main.py --part $([ $2 = small ] && echo 0 || echo 1)) || echo "FAILED main experiment ($?)"
echo "=== $(date -u +%FT%TZ) queue $2 finished"
