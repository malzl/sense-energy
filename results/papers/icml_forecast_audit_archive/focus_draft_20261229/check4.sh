#!/usr/bin/env bash
# Stage the draft and compare text and tables with the stored results. Prints failures only.
S=/tmp/claude-1018/s/717772030210/scratchpad/audit; PY=/home/malzn/sense-energy/.venv/bin/python
export CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR=$S/mpl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
bash $S/stage4.sh && (cd $S/stage/replication && $PY -B -m pytest -q -p no:cacheprovider practice/test_paper.py 2>&1 | grep -E "^E  +(Assert|assert|File|Key)|passed|failed|FAILED" | cut -c1-420 | tail -${1:-10})
/home/malzn/sense-energy/.venv/bin/ruff check --no-cache --config /home/malzn/sense-energy/pyproject.toml $S/draft4/replication/practice | tail -1
