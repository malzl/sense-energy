#!/usr/bin/env bash
# final_build2.sh            Build the staged draft with every test and figure script. Changes nothing in the paper folder.
# final_build2.sh install    The same, then install the result, fill the guides and pack the two archives.
set -euo pipefail
S=/tmp/claude-1018/s/533246995823/scratchpad; P=/home/malzn/sense-energy/results/papers/icml_forecast_audit; A=${P}_archive
PY=/home/malzn/sense-energy/.venv/bin/python; F=$S/final3; B=$A/before_fifth_round_20261223
export PYTHONDONTWRITEBYTECODE=1; mkdir -p $F
PACKAGE_DIR=$S/draft3/replication/practice $PY -B $A/package_practice.py
bash $S/stage3.sh
open=$(grep -n '\[\[[A-Z]' $S/stage/main.tex $S/stage/supplements.tex $S/draft3/docs/*.in) || true
[ -z "$open" ] || { echo "OPEN MARKERS:"; echo "$open" | cut -c1-200; [ "${1:-}" != install ] || exit 1; }
SRC=$S/stage BUILD_DIR=$F bash $A/build_check.sh | tee $F/build.log
W=$(grep -m1 "^build folder:" $F/build.log | cut -d' ' -f3); echo "$W" > $F/last
[ "${1:-}" = install ] || exit 0
grep -q "FAILED\| failed" $F/build.log && { echo "not installed: a step failed"; exit 1; }
grep -q "^overfull: 0$" $F/build.log || { echo "not installed: overfull boxes"; exit 1; }
OWN="main.tex supplements.tex references.bib Makefile main.pdf STATUS.md CLAIMS.md forecast_updates.html"
(cd $P && sha256sum --quiet -c $S/installed.sha256) || { echo "not installed: the files above changed since the last install"; exit 1; }
[ -f $B/main.tex ] || { echo "no backup of the installed version"; exit 1; }
cp $W/main.tex $W/supplements.tex $W/references.bib $W/Makefile $W/main.pdf $P/
cp $W/figures/*.pdf $P/figures/; cp $W/forecast_updates.html $P/
cmp -s $S/sheet/out2/audit_check.csv $P/audit_check/audit_check.csv && cp $S/sheet/out2/audit_check.pdf $P/audit_check/ || echo "the check sheet has been filled in: left alone"
rsync -a --exclude '__pycache__' $S/draft3/replication/ $P/replication/
$PY $S/draft3/fill_numbers.py $W/build/main.aux $P
sed -i "s/PAGES pages in all/$(grep -o '([0-9]* pages' $W/build/main.log | tail -1 | tr -dc 0-9) pages in all/" $P/STATUS.md
(cd $P && $PY -B $A/pack.py)
(cd $P && sha256sum $OWN figures/*.pdf replication/README.md replication/*/README.md > $S/installed.sha256)
echo installed
