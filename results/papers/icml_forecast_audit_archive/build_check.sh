#!/bin/bash
# Same steps as `make paper`, with independent parts side by side: tests in four groups, figure scripts, table checks.
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "${SRC:-$ROOT/results/papers/icml_forecast_audit}" && source "$ROOT/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
S=${BUILD_DIR:-/tmp}
work=$(mktemp -d $S/build.XXXXXX); export AUDIT_OUTPUTS="$work/outputs"; unset AUDIT_TABLES AUDIT_FIGURES
cp -r main.tex supplements.tex references.bib Makefile *.sty *.bst replication figures "$work/"
python -c "import peft" 2>/dev/null || export PYTHONPATH="$HOME/.cache/uv/archive-v0/-fKtwjxqn24etNfC${PYTHONPATH:+:$PYTHONPATH}"
echo "build folder: $work"; cd "$work/replication"
part() { n=$1; shift; ( export MPLCONFIGDIR="$work/mpl_$n"; nice -n 15 "$@" > "$work/part_$n.log" 2>&1; echo $? > "$work/part_$n.exit" ) & }
tests=$(grep -m1 -o "cacheprovider .*" ../Makefile | cut -d' ' -f2-)
i=0; for g in 0 1 2 3; do set[$g]=""; done
for t in $tests; do set[$((i % 4))]+=" $t"; i=$((i + 1)); done
for g in 0 1 2 3; do part tests$g python -B -m pytest -q -p no:cacheprovider --durations=4 ${set[$g]}; done
part tables python -B domains/paper_tables.py
part checks python -B -c "from pathlib import Path; from transfer_tables import check; check(); import issue_tables; issue_tables.check(); import update, interval_table; s=Path('../supplements.tex').read_text(); assert update.intermediate() in s and interval_table.intervals() in s"
export AUDIT_FIGURES=../figures
figs=(transfer_figures.py practice/figures.py issue_figures.py origin_split.py domains/draw.py issue_times/reproduce.py)
for f in "${figs[@]}"; do part fig_$(basename $f .py) python -B $f; done
part fig_design python -B -c "from visuals import design; design()"
part html python -B grid_view.py --output ../forecast_updates.html
wait
cd "$work"; mkdir -p build
tex() { pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex > build/tex.out 2>&1 || { tail -20 build/tex.out; exit 1; }; }
tex; BIBINPUTS=.: BSTINPUTS=.: bibtex build/main > build/bib.out; tex; tex; tex; cp build/main.pdf main.pdf
for f in part_*.exit; do [ "$(cat $f)" = 0 ] || { echo "FAILED $f"; tail -25 "${f%.exit}.log"; }; done
grep -h -E "[0-9]+ passed|[0-9]+ failed" part_tests*.log
echo "expected test files: $(echo $tests | wc -w)"; echo "overfull: $(grep -c Overfull build/main.log)"; echo "floats too large for a page: $(grep -c "Float too large" build/main.log)"; grep "undefined\|Output written" build/main.log | tail -3
