#!/usr/bin/env bash
# Keep the sources of the installed version beside the paper. Run after `final_build4.sh install`; a later run replaces the copy.
set -euo pipefail
S=/tmp/claude-1018/s/717772030210/scratchpad/audit; D=/home/malzn/sense-energy/results/papers/icml_forecast_audit_archive/claims_review_draft_20261227
mkdir -p $D/sheet/out3
cp $S/{final_build4,stage4,check4,layout4,contact,test_package,save_draft4}.sh $S/installed.sha256 $D/
cp $S/sheet/make_sheet.py $S/sheet/csv.keep2 $D/sheet/; cp $S/sheet/out3/audit_check.{csv,pdf} $D/sheet/out3/
rsync -a --delete --exclude '__pycache__' --exclude '.pytest_cache' $S/draft4/ $D/draft4/
du -sh $D
