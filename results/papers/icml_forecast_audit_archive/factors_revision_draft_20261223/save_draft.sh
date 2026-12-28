#!/usr/bin/env bash
# Keep the sources of the installed version beside the paper. Run after `final_build2.sh install`; a later run replaces the copy.
set -euo pipefail
S=/tmp/claude-1018/s/533246995823/scratchpad; D=/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/factors_revision_draft_20261223
mkdir -p $D/sheet/out2 $D/draft/docs
cp $S/{new_main,reader_main,new_supp,reader_supp,new_docs,load_tables,edit,check_docs,size_fill}.py $S/{final_build2,stage2,check2,layout2,test_package,save_draft}.sh $S/size_docs.txt $S/installed.sha256 $D/
cp $S/sheet/make_sheet.py $D/sheet/; cp $S/sheet/out2/audit_check.{csv,pdf} $D/sheet/out2/; cp $S/draft/docs/*.md.in $D/draft/docs/
rsync -a --delete --exclude '__pycache__' --exclude '.pytest_cache' $S/draft2/ $D/draft2/
cat > $D/README.md <<'T'
Sources of the version of 23 December 2026 (evening). The scripts expect to lie in one folder named S at the top of each
script (a scratch folder that may be gone): set S to this folder before use.
- main.tex: `new_main.py`, then the corrections in `reader_main.py`. supplements.tex: `new_supp.py`, then `reader_supp.py`.
  Both start from `../before_factors_revision_20261223/`, never from the installed files. Add changes at the end of the `reader_*` files.
- STATUS, CLAIMS and the READMEs: `new_docs.py` from the templates in `draft/docs/`, numbers of figures and tables filled in by `draft2/fill_numbers.py`.
- `draft2/` holds what differs from the version before: text, figures, tables and package files.
- `stage2.sh` puts both together, `check2.sh` runs the text tests, `layout2.sh` builds a PDF for viewing.
- `final_build2.sh` builds and tests everything, `final_build2.sh install` also installs. `installed.sha256` lists what was installed last.
T
du -sh $D
