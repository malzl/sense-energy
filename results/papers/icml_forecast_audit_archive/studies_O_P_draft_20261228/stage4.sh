#!/usr/bin/env bash
# Staging copy of the paper folder: the installed files with the new draft on top.
set -e
S=/tmp/claude-1018/s/717772030210/scratchpad/audit; P=/home/malzn/sense-energy/results/papers/icml_forecast_audit
mkdir -p $S/stage
rsync -a --delete --exclude build --exclude '*.zip' --exclude '__pycache__' $P/ $S/stage/
cp $S/draft4/paper/{main.tex,supplements.tex,references.bib,Makefile} $S/stage/
cp $S/draft4/paper/figures/*.pdf $S/stage/figures/ 2>/dev/null || true
rsync -a $S/draft4/replication/ $S/stage/replication/
