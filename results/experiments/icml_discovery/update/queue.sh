#!/bin/bash
set -eu
cd "$(dirname "$0")"
# Short context provides a full matched reforecast even if the longer run exhausts its time budget.
bash gpu.sh 1 "$1" test 1344 128 0 1
bash gpu.sh 1 "$1" test 32768 96 0 1
