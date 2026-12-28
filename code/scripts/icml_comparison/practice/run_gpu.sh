#!/usr/bin/env bash
# One short job at a time beside the main job of a card: third slot of the card, and the guard stops it
# as soon as another user needs the card. It waits at most WAIT seconds for the slot, so nothing stays
# queued. Usage: [CARD=1] run_gpu.sh <name> <script and arguments>
#
# Memory: a job first waits until the card has room for it. Jobs above 3 GB also wait until the German
# reserve-market fits of 22 December (25.6 GB at their peak) are through, so that those cannot run out.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
name=$1; shift
card=${CARD:-0}
export CUDA_VISIBLE_DEVICES=$card HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 BOLT_ROOT=${BOLT_ROOT:-/tmp/claude-1018/s/533246995823/scratchpad/bolt}
case $name in
  icml-smoke | icml-confirm) need=9000 ;;
  icml-size_tfm25) need=12000 ;;
  icml-grad_t3 | icml-clip_t3) need=25200 ;;
  icml-grad_t0 | icml-clip_t0) need=20400 ;;
  icml-size_t3) need=22300 ;;  # both are held to this by size_term.py
  icml-size_t0) need=14200 ;;
  icml-sizes | icml-chronos2) need=20400 ;;
  icml-crossed_tfm25) need=16400 ;;
  icml-sim_c2) need=6200 ;;
  *) need=2500 ;;
esac
need=${NEED:-$need}
room() {
  local free
  free=$(nvidia-smi -i $card --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
  [ "$free" -ge $((need + 800)) ] || return 1
  [ "$need" -le 3000 ] || ! pgrep -f "de_afrr_dec23_record_fit.sh|site-agent expert-run" > /dev/null
}
if [ -z "${INSIDE:-}" ]; then  # first the slot, then the memory: whoever holds the slot also holds memory
  export INSIDE=1
  exec flock -w "${WAIT:-3600}" /tmp/card$card.lane3 bash "$here/run_gpu.sh" "$name" "$@"
fi
until room && sleep 5 && room; do
  [ "$SECONDS" -lt "${ROOM_WAIT:-600}" ] || { echo "no room for $name within ${ROOM_WAIT:-600} s"; exit 4; }
  sleep 15
done
echo "=== $(date -u +%FT%TZ) $name: room for $need MiB on card $card"
exec bash ~/site-agent/scripts/gpu_guarded.sh "$name" \
  "cd $here && nice -n 5 ../../../../.venv/bin/python -Bu $*"
