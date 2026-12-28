#!/usr/bin/env bash
# Wait for just this card's timed pilot. Done files are shared with the pilot.
set -eu
card=$1
shift
while tmux has-session -t "=sense_ifs4_card$card" 2>/dev/null; do sleep 8; done
exec bash "$(dirname "$0")/ifs4.sh" "$card" "$@"
