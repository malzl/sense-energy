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
