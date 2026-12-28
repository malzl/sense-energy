#!/usr/bin/env bash
# TimeXer without one trust at a time on both cards (user, 28 December 2026: "yes, run it for both, you may use both gpus").
#   bash unseen_gpu.sh CARD INPUTS        INPUTS: temperature or rich. Two processes per card share the 54 fits; then the forecasts.
# Waits for the lane of the card and gives way to other users. Finished files are skipped, so it can be started again.
set -u
cd /home/malzn/sense-energy
CARD=$1 INPUTS=$2
RAM=/dev/shm/sense-extremes-1018
HERE=code/scripts/hospital_extremes
export CUDA_VISIBLE_DEVICES=$CARD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=$RAM/numba TIMEXER_DEVICE=cuda
PY="nice -n 10 .venv/bin/python -W ignore -u"
LOG=$RAM/unseen/logs/timexer_$INPUTS
if [ "$INPUTS" = rich ]; then
  FORECAST="$PY $HERE/run_rich.py timexer_trust issued s2026:3s w2010:3w s2022:3s s2026 w2010 s2022"
else
  FORECAST="$PY $HERE/run_scenarios.py timexer_trust temperature issued realised s2026 w2010"
fi
flock /tmp/card$CARD.lane bash /home/malzn/site-agent/scripts/gpu_guarded.sh sense_unseen_$INPUTS "cd /home/malzn/sense-energy
  for i in 0 1; do $PY $HERE/unseen_fit.py --inputs $INPUTS --part \$i 2 >> $LOG.fit\$i.log 2>&1 & done; wait
  $PY $HERE/unseen_fit.py --inputs $INPUTS >> $LOG.fit.log 2>&1 && $FORECAST >> $LOG.forecast.log 2>&1; echo ended with \$?"
echo "UNSEEN TIMEXER $INPUTS FINISHED $(date -u +%FT%TZ)"
