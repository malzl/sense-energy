Sources of the version installed on 25 December 2026, 13:43 UTC (the bias leads again: new order of the main text, Figure 1 with the
design and the curve for SENSE, the default search in two paragraphs). The version before it is in `../before_bias_first_20261225/`,
its sources in `../pivot_draft_20261223/`.

- `draft4/` is the source. Edit `draft4/paper/main.tex`, `draft4/paper/supplements.tex`, the guides `draft4/docs/*.md.in` and
  `draft4/replication/practice/test_paper.py` directly. Numbers of figures, tables and sections in the guides are placeholders
  that `draft4/fill_numbers.py` fills.
- The study scripts in `draft4/replication/practice/` are copies. Edit them in `code/scripts/icml_comparison/practice/`, except
  `tables.py`, `figures.py` and `test_paper.py`, which exist only here. `draft4/replication/domains/draw.py` (Figure 2) also
  exists only in the replication package. Figure 1 is drawn by `visuals.design` of the installed replication folder.
- The scripts name a scratch folder S at their top, which may be gone. Copy this folder to a scratch place and set S to it
  before use. `stage4.sh` puts the installed files and the draft together, `check4.sh` runs the text tests (46), `layout4.sh`
  builds a PDF for viewing, `final_build4.sh` builds and tests everything (162 tests, about 20 s), and
  `final_build4.sh install` also installs. Before an install, copy the installed version to a new `../before_*` folder and
  name it in `final_build4.sh` (variable B). `installed.sha256` lists what was installed last. The installation stops if any
  of these files has changed since.
- `save_draft4.sh` copies the scratch sources back to this folder after an install.
