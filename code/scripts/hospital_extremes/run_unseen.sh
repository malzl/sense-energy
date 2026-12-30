#!/usr/bin/env bash
# Models on hospitals they have not seen in training: every part leaves out one trust at a time (18 trusts).
#   setsid nohup bash run_unseen.sh "2026-12-23 22:00" > LOG 2>&1 < /dev/null &      (time in UTC)
# GPU=1 adds the GPU part. CPU: causal machine learning (4 processes) and LightGBM (2 processes). GPU: TimeXer on card 0 only, in turns of about
# 12 minutes on the shared lane; it gives way to other users. Finished files are skipped, so it can be started again.
# To cancel, before or after the start: bash run_unseen.sh --cancel
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
ROOT=$PWD
HERE=code/scripts/hospital_extremes
RAM=${RAM:-/dev/shm/sense-extremes-1018}
LOGS=$RAM/unseen/logs
LANE=${LANE:-/tmp/card0.lane3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR=$RAM/numba
PY="nice -n 10 .venv/bin/python -W ignore -u"
VARIANTS="issued realised s2026 w2010"
say() { echo "$(date -u +%FT%TZ) $*"; }

turns() {  # turns NAME COMMAND: exit code 75 of the command means that work remains
  local left code
  for _ in $(seq 200); do
    left=$(mktemp)
    CUDA_VISIBLE_DEVICES=0 flock "$LANE" bash "$ROOT/../site-agent/scripts/gpu_guarded.sh" "$1" \
      "echo \$\$ > $RAM/unseen/gpu.pid; cd '$ROOT' && $2; echo \$? > $left; rm -f $RAM/unseen/gpu.pid"
    code=$(cat "$left"); rm -f "$left"
    [ "$code" = 75 ] || break
    sleep 5
  done
  say "$1 ended with $code"
  [ "$code" = 0 ]
}

causal() {
  export CUDA_VISIBLE_DEVICES=
  seq 0 17 | xargs -P 4 -I{} sh -c "test -s $RAM/rehearsal/new_{}.csv || $PY $HERE/new_hospital_ml.py {}" \
    && $PY $HERE/new_hospital_ml.py
  say "causal machine learning ended with $?"
}

trees() {
  export CUDA_VISIBLE_DEVICES=
  $PY $HERE/run_scenarios.py "$1" temperature $VARIANTS
  say "$1 ended with $?"
}

timexer() {
  turns sense_unseen_fit "$PY $HERE/unseen_fit.py --minutes 10" \
    && turns sense_unseen_forecast "TIMEXER_DEVICE=cuda $PY $HERE/run_scenarios.py timexer_trust temperature $VARIANTS --minutes 12"
}

cancel() {  # the runner with everything below it, and the GPU command, which has its own session
  local f pid
  for f in run.pid gpu.pid; do
    pid=$(cat "$RAM/unseen/$f" 2> /dev/null) || continue
    if [ "$(ps -o pgid= -p "$pid" 2> /dev/null | tr -d ' ')" = "$pid" ] && [ "$(ps -o user= -p "$pid")" = "$(id -un)" ] \
      && ps -o args= -p "$pid" | grep -Eq "run_unseen.sh|$RAM/unseen/gpu.pid"; then
      kill -- "-$pid" && say "stopped $f $pid"
    fi
    rm -f "$RAM/unseen/$f"
  done
}

main() {
  mkdir -p "$LOGS" "$NUMBA_CACHE_DIR"
  echo $$ > $RAM/unseen/run.pid
  say "waiting until $1 UTC"
  while [ "$(date -u +%s)" -lt "$(date -u -d "$1" +%s)" ]; do sleep 20; done
  say "start"
  causal > "$LOGS/causal.log" 2>&1 &
  trees lightgbm_trust > "$LOGS/lightgbm_trust.log" 2>&1 &
  trees lightgbm_all > "$LOGS/lightgbm_all.log" 2>&1 &
  # The GPU part runs only with GPU=1 (user, 23 December 2026, 16:25 UTC: "no more gpu usage").
  if [ "${GPU:-0}" = 1 ]; then timexer > "$LOGS/timexer.log" 2>&1 & else say "GPU part (TimeXer) held back"; fi
  wait
  say "all parts ended"
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY $HERE/unseen_results.py > "$LOGS/results.log" 2>&1
  say "results ended with $?"
  grep -h " ended with " "$LOGS"/*.log
  say "UNSEEN RUNS FINISHED"
}

case "${1:-}" in
  --source) ;;
  --cancel) cancel ;;
  *) main "$@" ;;
esac
