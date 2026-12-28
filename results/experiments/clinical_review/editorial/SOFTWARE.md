# Supplementary Software

**Forecasting peak electricity imports and scheduling heat storage at English hospitals**

This local review archive includes Python scripts, aggregate results, documentation, a licence and a file manifest. Paths follow the hospital study repository. The LaTeX source archive provides the full artwork and bibliography. The software archive includes copies of the text for checking the numerical tables. The MIT licence covers the project code. Rights to third-party data and material remain with their providers.

## Checks possible using this archive alone

In the root of the extracted software archive, run the following commands. The first uses only the Python standard library. The second verifies file integrity on systems with GNU coreutils.

```sh
python3 results/experiments/clinical_review/editorial/check_tables.py
sha256sum --check SHA256SUMS
```

The check compares all three main tables against the aggregate results, tests the six-hospital comparisons in Supplementary Data 2 and verifies the all-day results in Figure 7. To redraw Figure 7 from included aggregate CSVs, use Python with NumPy, pandas and Matplotlib.

```sh
python3 results/experiments/clinical_review/editorial/storage_figure.py
python3 results/experiments/clinical_review/editorial/framework_e.py
```

Figure 1e is schematic. The other Figure 1 panels, Figures 2–6 and the original supplementary figures use the study repository's data and plotting dependencies.

## Case-level reproduction for authorised researchers

The software does not distribute individual meter readings, visits, site identifiers, model weights, case-level forecasts or the complete study environment. A full numerical rerun needs a study checkout with the authorised data extracts, annual returns, issued forecasts, reanalysis, saved benchmark files, previous ensemble errors and gas-model inputs. See [the experiment record](results/experiments/clinical_review/revision/METHODS.md) for run stages, model versions, cached controls and assumptions. The supplied [verification record](results/experiments/clinical_review/revision/checks.json) identifies the document versions associated with this run. Local pdfLaTeX builds can generate different PDF metadata.

In a working checkout with the required inputs, run from its root with the Python and Chronos environments configured as in the experiment record.

```sh
bash results/experiments/clinical_review/revision/reproduce.sh
.venv/bin/python results/experiments/clinical_review/editorial/decision_comparison.py
.venv/bin/python results/experiments/clinical_review/editorial/storage_figure.py --refresh
python3 results/experiments/clinical_review/editorial/check_tables.py
```

The [Data 2 guide](results/experiments/clinical_review/editorial/draft/README.md) defines the empirical scores and the reference for each contrast. For 560 profiles the calculation reuses each weather error trajectory for all 20 subdivisions of its paired import profile. Comparisons are conditional on the published simulation assumptions.
