#!/usr/bin/env bash
# Keep the sources of the installed version beside the paper. Run after `final_build4.sh install`; a later run replaces the copy.
set -euo pipefail
S=/tmp/claude-1018/s/533246995823/scratchpad; D=/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/pivot_draft_20261223
mkdir -p $D/sheet/out3 $D/changes/tests4
cp $S/{final_build4,stage4,check4,layout4,contact,test_package,save_draft4}.sh $S/installed.sha256 $D/
cp $S/pivot_supp.py $S/pivot_docs.py $S/status_top.md $D/changes/
cp $S/tests4/*.py $D/changes/tests4/
cp $S/sheet/make_sheet.py $D/sheet/; cp $S/sheet/out3/audit_check.{csv,pdf} $D/sheet/out3/
rsync -a --delete --exclude '__pycache__' --exclude '.pytest_cache' $S/draft4/ $D/draft4/
cat > $D/README.md <<'T'
Sources of the version installed on 25 December 2026 (further default searches, study N, added to the version of 23 December).

- `draft4/` is the source. Edit `draft4/paper/main.tex`, `draft4/paper/supplements.tex`, the guides `draft4/docs/*.md.in` and
  `draft4/replication/practice/test_paper.py` directly. Numbers of figures, tables and sections in the guides are placeholders
  that `draft4/fill_numbers.py` fills.
- The study scripts in `draft4/replication/practice/` are copies. Edit them in `code/scripts/icml_comparison/practice/`, except
  `tables.py`, `figures.py` and `test_paper.py`, which exist only here.
- The scripts name a scratch folder S at their top, which may be gone. Set S to this folder before use.
  `stage4.sh` puts the installed files and the draft together, `check4.sh` runs the text tests, `layout4.sh` builds a PDF for
  viewing, `final_build4.sh` builds and tests everything, and `final_build4.sh install` also installs.
  `installed.sha256` lists what was installed last. The installation stops if any of these files has changed since.
- `changes/` holds the scripts that led from `../fifth_round_draft_20261223/draft3/` to the appendix, the guides and the tests of
  this version. They are kept for the record only. Running them again would overwrite later edits.
T
du -sh $D
