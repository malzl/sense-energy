#!/usr/bin/env bash
# Tests of the packaged study scripts on the public panel, three groups side by side after one parse.
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export UCI_ZIP=/tmp/icml-iv-public/uci.zip AUDIT_OUTPUTS=/tmp/claude-1018/s/717772030210/scratchpad/audit/pkgout HF_HUB_OFFLINE=1
PY=/home/malzn/sense-energy/.venv/bin/python
cd ${PKG:-/home/malzn/sense-energy/results/papers/icml_forecast_audit}/replication/practice
nice $PY -c "import design; print(design.electricity('uci')[0].shape)"
run() { nice $PY -m pytest -q -p no:cacheprovider "$@" 2>&1 | tail -n 6; }
run test_design.py test_report.py test_crossed.py test_turns.py test_factors.py test_size_term.py & run test_confirm.py test_confirm_report.py & run test_ridge.py test_ridge_terms.py test_library_example.py test_trees.py test_gradient_report.py test_skill_curves.py & 
printf "%s\n" fits gradients clipping steps similarity site_rules saved_curves skill_curves confirm trees gradient_report similarity_report ridge ridge_terms library_example library_queue library_report crossed turns report factors shares ridge_shares bias_parts size_term size_report | nice xargs -P 5 -I@ sh -c '$0 -c "import @" 2>&1 | tail -n 1' $PY; echo imports checked
wait
