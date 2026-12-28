# Forecasting Rapid Changes with Finite Ensembles

[Read the complete anonymous ICML draft](main.pdf). The eight main pages contain the theory, method, experiments, clinical application and discussion. Pages 9 and 10 contain the declarations and references. All nine appendices follow in the same file. PDF bookmarks link to each section.

The source archive `icml2027_source.zip` builds one document from `main.tex` and `supplements.tex`. Run pdfLaTeX, BibTeX and two further pdfLaTeX passes on `main`. The optional code archive `reproduction.zip` contains the reference implementation and the numerical checks described in [the reproduction notes](reproduction/README.md).

## Scope for review

This draft treats the paper as a general contribution to probabilistic forecasting. It separates the restriction imposed by the finite set of quantile values from the performance of one algorithm. It uses SENSE as a separate application. The studies reuse research datasets and some previously examined periods. The main public comparison excludes the cases used during this round of development, and the same series may be represented in both sets. The paired intervals do not account for method selection. The decision to compare with the original PathFM trajectories, Gaussian smoothing and optimised permutations is important to the interpretation.

Before any conference submission the authors need to review the mathematical arguments, literature, code, results, licence terms, overlap with concurrent work and the AI disclosure. No completed human verification is claimed in this draft.

## Running the local research scripts

The complete local environment also includes the earlier forecast code, public benchmark inputs and licensed SENSE archives. From the project root one can set the paths as follows.

```sh
export G="$PWD/results/papers/icml_literature_review/pfn_general"
export C="$G/calibration"
export PYTHONPATH="$C:$G"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHON="$PWD/.venv/bin/python"
cd results/papers/icml_forecast_resolution/analysis
```

The Python scripts compile small C++17 helpers into temporary directories. The scripts use the following inputs.

| Script | Analysis and inputs |
| --- | --- |
| `controlled.py` | Smooth Gaussian trajectories and reflected paths |
| `repeats.py` | Public profiles from the local fev archive. Use `PROFILE_SIZE=8`, `16` and `32` in separate runs |
| `attainable.py`, `limits.py` | Bounds for the maximum change against the historical distribution and the observation |
| `matching.py` | Dynamic programming and assignment bounds on distortion, exhaustive tests and public and clinical counts |
| `expanded.py --envelopes` | Public PathFM and Chronos-3 Base forecasts on the 36,118 remaining cases |
| `clinical.py --bands` | Fresh PathFM trajectories with archived clinical quantile forecasts and repeated comparisons outside the development sample |
| `robustness.py`, `thinning.py` | Initial public model draws and earlier SENSE forecasts |
| `verify.py`, `tables.py`, `figures.py` | Numerical checks, selected table rows and all manuscript figures |

Use the virtual environment above for CPU work. The two inference scripts need the local PathFM Python environment and `PATHFM_ROOT` pointing to the checkout and model directory. The Chronos-3 worker uses a separate environment. Both scripts require `CUDA_VISIBLE_DEVICES=0` and check for a single visible device. Only aggregate SENSE outputs are saved. The earlier weather comparisons and the common level experiment originate from `nhs.py` and `growth.py` in the calibration directory. The anonymous implementation runs independently of these repository scripts. No raw records or model caches are included in either archive.
