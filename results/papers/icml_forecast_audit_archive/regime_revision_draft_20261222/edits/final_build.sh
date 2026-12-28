#!/usr/bin/env bash
# final_build.sh            Build the staged draft with every test and figure script. Changes nothing in the paper folder.
# final_build.sh install    The same, then install the result, fill the guides and pack the two archives.
set -euo pipefail
S=/tmp/claude-1018/s/533246995823/scratchpad; P=/home/malzn/sense-energy/results/papers/icml_forecast_audit; A=${P}_archive
PY=/home/malzn/sense-energy/.venv/bin/python; F=$S/final
$S/rev/check.sh 6
open=$(grep -nE '\\pend\{|%(TEXT|CAP|CAPFIG|ROWS|GAPRESULTS|SIZE|GRADIENTS)|\[OPEN' $S/stage/main.tex $S/stage/supplements.tex; grep -n '\[\[' $S/draft/docs/*.in) || true
[ -z "$open" ] || { echo "OPEN MARKERS:"; echo "$open" | cut -c1-200; [ "${1:-}" != install ] || exit 1; }
SRC=$S/stage BUILD_DIR=$F bash $A/build_check.sh | tee $F/build.log
W=$(grep -m1 "^build folder:" $F/build.log | cut -d' ' -f3); echo "$W" > $F/last
[ "${1:-}" = install ] || exit 0
grep -q "FAILED\| failed" $F/build.log && { echo "not installed: a step failed"; exit 1; }
grep -q "^overfull: 0$" $F/build.log || { echo "not installed: overfull boxes"; exit 1; }
[ -f $A/before_regime_revision_20261222/main.tex ] || { echo "no backup of the installed version"; exit 1; }
OWN="main.tex supplements.tex references.bib Makefile main.pdf STATUS.md CLAIMS.md forecast_updates.html"
if [ -f $S/installed.sha256 ]; then
  (cd $P && sha256sum --quiet -c $S/installed.sha256) || { echo "not installed: the files above changed since the last install"; exit 1; }
else
  for f in $OWN; do cmp $P/$f $A/before_regime_revision_20261222/$f || { echo "not installed: $f differs from the backup"; exit 1; }; done
fi
cp $W/main.tex $W/supplements.tex $W/references.bib $W/Makefile $W/main.pdf $P/
cp $W/figures/*.pdf $P/figures/; cp $W/forecast_updates.html $P/
$PY $S/draft/fill_numbers.py $W/build/main.aux $P
(cd $P && $PY -B $A/pack.py)
(cd $P && sha256sum $OWN figures/*.pdf replication/README.md replication/*/README.md > $S/installed.sha256)
echo installed
