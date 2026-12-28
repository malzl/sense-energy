# sense-energy

Energy demand forecasting for NHS hospitals.

Forecasting site-level electricity (and gas/heat) demand for NHS acute and community
sites, to support procurement, flexibility/DSR participation, and net-zero reporting.

## Research results

The [forecasting handoff](HANDOFF.md) brings together the model comparisons, trust-peak experiments, verification lessons from the Pinson lectures and links to the briefing.

The current paper, earlier studies and technical outputs each have one entry in the [research results index](results/README.md). [Hospital forecasting manuscript](results/experiments/clinical_review/profiles/revision/main.pdf) · [Illustrated reports](results/site/index.html)

## Repository layout

| Directory | Contents |
|---|---|
| [results/](results/README.md) | Papers, study reports, experiments, rendered pages and briefings |
| [doc/](doc/README.md) | Project scope, data dictionary, source provenance, governance and methods |
| [code/src/sense_energy/](code/src/sense_energy/) | Python package for data preparation, forecasting and evaluation |
| [code/scripts/](code/scripts/) | Study runners, report generators and operational scripts |
| [code/configs/](code/configs/) and [code/tests/](code/tests/) | Experiment configurations and tests |
| [code/data/](code/data/README.md) | Local input archives, external sources and processed data |
| [code/models/](code/models/) and [code/notebooks/](code/notebooks/) | Model files and exploratory notebooks |

## Getting started

```bash
git clone <repo-url> sense-energy
cd sense-energy
make setup                 # venv + editable install + pre-commit hooks
source .venv/bin/activate
cp .env.example .env       # then fill in any API keys
pytest
```

## Foundation models

Chronos-2, TimesFM 3.0 and TabPFN v3 (incl. its time-series checkpoint) are
optional: `pip install -e ".[models]"` after installing a torch build that
matches the GPU driver (see the comment in `pyproject.toml`). Weights live in
the HuggingFace cache (`~/.cache/huggingface/hub`), not in the repo. Use the
idle card: `CUDA_VISIBLE_DEVICES=1`.

## Workflow

```bash
make data        # raw -> interim -> processed
make features    # processed -> model-ready feature table
make train       # fit a model, write to code/models/
make evaluate    # backtest, write metrics and figures to results/experiments/
```

Each step is also available directly:

```bash
python -m sense_energy.cli build-dataset --config code/configs/data.yaml
```

## Data

**No data is committed to this repository.** `code/data/` is git-ignored end to end.
Drop source files into `code/data/raw/` and record their provenance in
[doc/data_dictionary.md](doc/data_dictionary.md). See
[doc/data_governance.md](doc/data_governance.md) before sharing anything derived
from NHS site data.

## Conventions

- Logic lives in `code/src/sense_energy/`; notebooks import from it, never the reverse.
- Every stage is driven by a YAML config in `code/configs/` — no hard-coded paths.
- Time series validation is **always** forward-chaining; never random k-fold.
- All timestamps are stored UTC, tz-aware; local time (Europe/London) is a display concern.
