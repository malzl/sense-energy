#!/usr/bin/env bash
# Assemble the supplement, stage the draft and run the number checks. Prints failures only.
S=/tmp/claude-1018/s/533246995823/scratchpad; PY=/home/malzn/sense-energy/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR=$S/mpl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
(cd $S/draft && $PY -B edit_supp.py | tail -4) && bash $S/stage.sh && (cd $S/stage/replication && $PY -B -m pytest -q -p no:cacheprovider practice/test_paper.py 2>&1 | grep -E "^E  +(Assert|assert|File|Key)|passed|failed|FAILED" | cut -c1-420 | tail -${1:-10})
/home/malzn/sense-energy/.venv/bin/ruff check /home/malzn/sense-energy/results/papers/icml_forecast_audit/replication/practice | tail -1
