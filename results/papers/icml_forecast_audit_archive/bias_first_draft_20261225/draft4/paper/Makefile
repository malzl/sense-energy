PYTHON ?= python3
.PHONY: paper check
paper: check
	cd replication && AUDIT_FIGURES=../figures $(PYTHON) -B -c "from visuals import design; design()"
	cd replication && AUDIT_FIGURES=../figures $(PYTHON) -B transfer_figures.py
	cd replication && AUDIT_FIGURES=../figures $(PYTHON) -B practice/figures.py
	cd replication && AUDIT_FIGURES=../figures $(PYTHON) -B issue_figures.py
	cd replication && AUDIT_FIGURES=../figures $(PYTHON) -B origin_split.py
	cd replication && AUDIT_FIGURES=../figures $(PYTHON) -B domains/draw.py
	cd replication && AUDIT_FIGURES=../figures $(PYTHON) -B issue_times/reproduce.py
	mkdir -p build
	cd replication && $(PYTHON) -B grid_view.py --output ../forecast_updates.html
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	BIBINPUTS=.: BSTINPUTS=.: bibtex build/main
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	cp build/main.pdf main.pdf

check:
	cd replication && $(PYTHON) -B domains/paper_tables.py
	cd replication && $(PYTHON) -B -m pytest -q -p no:cacheprovider test_issue_extension.py test_comparison_checks.py test_update.py test_update_grid.py test_grid_tables.py test_forecast_transfer.py test_transfer_tables.py test_walk.py test_comparison.py power_test.py vary_test.py bridge_test.py clipping_test.py vary_fold_test.py modern_test.py refit_test.py issue_times/test_issue_times.py test_summary_table.py test_gap_comparison.py test_score_reuse.py test_application_scope.py test_history_table.py test_issue_lora.py test_origin_split.py history/test_history.py practice/test_paper.py
	cd replication && $(PYTHON) -B -c "from transfer_tables import check; check(); import issue_tables; issue_tables.check()"
	cd replication && $(PYTHON) -B -c "from pathlib import Path; import update, interval_table; s=Path('../supplements.tex').read_text(); assert update.intermediate() in s and interval_table.intervals() in s"
