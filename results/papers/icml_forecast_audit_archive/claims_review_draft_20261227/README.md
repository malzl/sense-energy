Sources of the version installed on 27 December 2026, 19:13 UTC (second review: new title, abstract with fewer claims, the
claims made exact, Figure 2 with the direct comparison of accuracy, the figure on accuracy by origin in the appendix). The version
before it is in `../before_claims_review_20261227/`, its sources in `../bias_first_draft_20261225/`.

- `draft4/` is the source. Edit `draft4/paper/main.tex`, `draft4/paper/supplements.tex`, the guides `draft4/docs/*.md.in` and
  `draft4/replication/practice/test_paper.py` directly. Numbers of figures, tables and sections in the guides are placeholders
  that `draft4/fill_numbers.py` fills.
- The study scripts in `draft4/replication/practice/` are copies. Edit them in `code/scripts/icml_comparison/practice/`, except
  `tables.py`, `figures.py` and `test_paper.py`, which exist only here. `draft4/replication/domains/draw.py` (Figure 2 and the appendix figure on the benefit of updating) also
  exists only in the replication package. Figure 1 is drawn by `visuals.design`; since this version `draft4/replication/visuals.py`
  is the copy to edit.
- The scripts name a scratch folder S at their top, which may be gone. Copy this folder to a scratch place and set S to it
  before use. `stage4.sh` puts the installed files and the draft together, `check4.sh` runs the text tests (48), `layout4.sh`
  builds a PDF for viewing, `final_build4.sh` builds and tests everything (164 tests, about 20 s), and
  `final_build4.sh install` also installs. Before an install, copy the installed version to a new `../before_*` folder and
  name it in `final_build4.sh` (variable B). `installed.sha256` lists what was installed last. The installation stops if any
  of these files has changed since.
- `save_draft4.sh` copies the scratch sources back to this folder after an install.
