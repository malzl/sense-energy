#!/usr/bin/env bash
# final_build4.sh            Build the staged draft with every test and figure script. Changes nothing in the paper folder.
# final_build4.sh install    The same, then install the result, fill the guides and pack the two archives.
set -euo pipefail
S=/tmp/claude-1018/s/717772030210/scratchpad/audit; P=/home/malzn/sense-energy/results/papers/icml_forecast_audit; A=${P}_archive
PY=/home/malzn/sense-energy/.venv/bin/python; F=$S/final4; B=$A/before_cpu_fits_20261228
export PYTHONDONTWRITEBYTECODE=1; mkdir -p $F
PACKAGE_DIR=$S/draft4/replication/practice $PY -B $A/package_practice.py
bash $S/stage4.sh
open=$(grep -n '\[\[[A-Z]' $S/stage/main.tex $S/stage/supplements.tex $S/draft4/docs/*.in) || true
[ -z "$open" ] || { echo "OPEN MARKERS:"; echo "$open" | cut -c1-200; [ "${1:-}" != install ] || exit 1; }
SRC=$S/stage BUILD_DIR=$F bash $A/build_check.sh | tee $F/build.log
W=$(grep -m1 "^build folder:" $F/build.log | cut -d' ' -f3); echo "$W" > $F/last
[ "${1:-}" = install ] || exit 0
grep -q "FAILED\| failed" $F/build.log && { echo "not installed: a step failed"; exit 1; }
grep -q "^overfull: 0$" $F/build.log || { echo "not installed: overfull boxes"; exit 1; }
grep -q "^floats too large for a page: 0$" $F/build.log || { echo "not installed: a float runs off its page"; exit 1; }
OWN="main.tex supplements.tex references.bib Makefile main.pdf STATUS.md CLAIMS.md forecast_updates.html"
(cd $P && sha256sum --quiet -c $S/installed.sha256) || { echo "not installed: the files above changed since the last install"; exit 1; }
[ -f $B/main.tex ] || { echo "no backup of the installed version"; exit 1; }
cp $W/main.tex $W/supplements.tex $W/references.bib $W/Makefile $W/main.pdf $P/
cp $W/figures/*.pdf $P/figures/; cp $W/forecast_updates.html $P/
if cmp -s $S/sheet/csv.keep2 $P/audit_check/audit_check.csv || cmp -s $S/sheet/out3/audit_check.csv $P/audit_check/audit_check.csv; then
  cp $S/sheet/out3/audit_check.{pdf,csv} $P/audit_check/
else echo "the check sheet has been filled in: left alone"; fi
rsync -a --exclude '__pycache__' $S/draft4/replication/ $P/replication/
$PY $S/draft4/fill_numbers.py $W/build/main.aux $P
sed -i "s/PAGES pages in all/$(grep -o '([0-9]* pages' $W/build/main.log | tail -1 | tr -dc 0-9) pages in all/" $P/STATUS.md
(cd $P && $PY -B $A/pack.py)
(cd $P && sha256sum $OWN figures/*.pdf replication/README.md replication/*/README.md > $S/installed.sha256)
echo installed
