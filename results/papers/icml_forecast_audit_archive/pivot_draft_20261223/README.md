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
