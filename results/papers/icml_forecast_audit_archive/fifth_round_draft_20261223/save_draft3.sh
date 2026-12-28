#!/usr/bin/env bash
# Keep the sources of the installed version beside the paper. Run after `final_build3.sh install`; a later run replaces the copy.
set -euo pipefail
S=/tmp/claude-1018/s/533246995823/scratchpad; D=/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/fifth_round_draft_20261223
mkdir -p $D/sheet/out2 $D/changes
cp $S/{final_build3,stage3,check3,layout3,test_package,save_draft3}.sh $S/installed.sha256 $D/
cp $S/fifth_{main,supp,tests,docs}.py $D/changes/
cp $S/sheet/make_sheet.py $D/sheet/; cp $S/sheet/out2/audit_check.{csv,pdf} $D/sheet/out2/
rsync -a --delete --exclude '__pycache__' --exclude '.pytest_cache' $S/draft3/ $D/draft3/
cat > $D/README.md <<'T'
Sources of the version after the fifth review round (23 December 2026, evening).

- `draft3/` is the source. Edit `draft3/paper/main.tex`, `draft3/paper/supplements.tex` and the guides `draft3/docs/*.md.in`
  directly. Numbers of figures, tables and sections in the guides are placeholders that `draft3/fill_numbers.py` fills.
- The study scripts in `draft3/replication/practice/` are copies. Edit them in `code/scripts/icml_comparison/practice/`, except
  `tables.py`, `figures.py` and `test_paper.py`, which exist only here.
- The scripts name a scratch folder S at their top, which may be gone. Set S to this folder before use.
  `stage3.sh` puts the installed files and the draft together, `check3.sh` runs the text tests, `layout3.sh` builds a PDF for
  viewing, `final_build3.sh` builds and tests everything, and `final_build3.sh install` also installs.
  `installed.sha256` lists what was installed last. The installation stops if any of these files has changed since.
- `changes/` holds the edits that led from `../before_fifth_round_20261223/` to this version, for the record.
T
du -sh $D
