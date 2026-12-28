#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${RUN_CACHE:?Provide the directory populated by forecast.py}"
: "${V:=python}"
# Three independent CPU fits plus a small direct comparison against repair.fit.
pids=()
for job in 20 05 00 check
do
  "$V" -Bu weekly.py "$job" &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"
do
  wait "$pid" || rc=1
done
if [ "$rc" -ne 0 ]
then
  exit "$rc"
fi
"$V" -Bu diagnostics.py
