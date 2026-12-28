Sources of the version of 23 December 2026 (evening). The scripts expect to lie in one folder named S at the top of each
script (a scratch folder that may be gone): set S to this folder before use.
- main.tex: `new_main.py`, then the corrections in `reader_main.py`. supplements.tex: `new_supp.py`, then `reader_supp.py`.
  Both start from `../before_factors_revision_20261223/`, never from the installed files. Add changes at the end of the `reader_*` files.
- STATUS, CLAIMS and the READMEs: `new_docs.py` from the templates in `draft/docs/`, numbers of figures and tables filled in by `draft2/fill_numbers.py`.
- `draft2/` holds what differs from the version before: text, figures, tables and package files.
- `stage2.sh` puts both together, `check2.sh` runs the text tests, `layout2.sh` builds a PDF for viewing.
- `final_build2.sh` builds and tests everything, `final_build2.sh install` also installs. `installed.sha256` lists what was installed last.
