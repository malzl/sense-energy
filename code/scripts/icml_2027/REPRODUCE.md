# Reproducing the forecast update experiment

The study compares two forecasts for the same outcomes. The deliberate training examples must never be used to estimate deployment accuracy. The reference checkpoint, each exposure condition and the disjoint comparisons are evaluated separately.

## Inputs and software

Follow [INPUTS.md](INPUTS.md) for the Python environment, the additional wheel for TinyTimeMixer, the model checksums and the three public electricity archives. The pilots and primary experiments use the CPU. The observed environment used Python 3.13, the original PyTorch 2.5.1 build, CPU operators, Linux and TeX Live. For figures and PDF checks install Matplotlib 3.11.1 and pypdf 6.18.0. Use the same hardware and CPU thread counts where possible. Floating point differences in training can accumulate. Fit the archived procedure without replacing source revisions, random seeds or time periods.

From the project root and an activated Python environment run the following commands. Only the two fetch commands contact public data or model hosts. They transmit no clinical data. If a pinned public file has changed, obtain the corresponding archived object with the reported SHA-256 digest.

```bash
P=code/scripts/icml_2027
python "$P/pilot_inputs.py" --download
python "$P/noaa.py" --fetch
python "$P/pilot_inputs.py"
python "$P/noaa.py"
```

For SENSE, request access to the [NHS consumption dataset](https://data.sdr-sense.org.uk/datasets/nhs_energy_consumption) through an institutional account. Describe the research, access arrangements, UK processing environment, people requiring access and planned aggregate outputs. Follow the [SENSE access guidance](https://www.sdr-sense.org.uk/faqs) and any project specific approval and output review requirements. Use the source through 8 May 2026. A later release or altered file will not pass the recorded digest. Place the original file at the standard private path in INPUTS.md for the full build. The command that runs the exposure analysis uses this path directly. The alternative SENSE_RAW override applies only to the initial development runner.

## Public experiment without SENSE

To run only the public main comparisons, export the downloaded input paths from INPUTS.md. These commands produce the public equivalents of the primary table and assignment diagnostics. The regional command scores the unadapted reference only. The runner prevents overwriting a completed evaluation. Use an empty checkout to reproduce previous records.

```bash
export BOLT_TINY="$PILOT_INPUTS/bolt" UCI_ZIP="$PILOT_INPUTS/uci.zip"
export FEV_DATA="$PILOT_INPUTS/fev/d3e7e720f4158eab03ebcb021f1cce779cd92acc"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$P/confirm.py" uci
python "$P/confirm.py" noaa
python "$P/confirm.py" regional
python "$P/sparse.py" --sources uci
python "$P/rebuild_pilots.py" --out results/experiments/icml_2027 --only crops-uci-103
python "$P/crop_contrasts.py" --source uci
```

## Complete build on an authorised machine

The typesetting tools require pdflatex, bibtex, the official ICML 2027 LaTeX files and the packages loaded by main.tex. The complete manuscript is in two TeX files. The tables are written into the manuscripts between named comments. The figures come from aggregate score tables. All the paper tables and figures can be rebuilt with one command when the raw inputs are in place.

```bash
make paper
python "$P/verify_results.py" --exact
python "$P/tables.py" --check
python "$P/anonymity.py" --require-raw
```

The build uses .venv/bin/python when available. Set ICML_PYTHON to use another interpreter. It checks public files, runs missing experiments, validates hashes, replaces the numerical rows, regenerates the figures and compiles one review PDF. If the machine has capacity, SOURCE_JOBS, PILOT_JOBS and SENSITIVITY_JOBS control concurrent processes. Each controlled main comparison uses three parallel assignments in addition to the reference forecast. Higher concurrency can slow down the build on a shared machine.

For an entirely new reproduction start from a clean checkout without results/experiments/icml_2027. On a subsequent invocation completed fits are reused. The archived results consist of aggregate CSVs with sample counts, means, reweighting intervals and plan identifiers. No individual forecasts or adapted weights are saved. The JSON files give the evaluation records and hashes. The optional --exact flag checks all primary CSV bytes against record.json, which was captured at the first evaluation. The timing comparisons and sensitivity checks have their own files in the parent directory. Only the full comparison uses evaluation periods. Later whole model and schedule comparisons use the earlier development samples.

The frozen electricity scores and the supplementary transfer scores are disjoint from the deliberately exposed comparisons as estimands, but may use some of the same observations. In particular, do not add the numbers of matched and full sample cases to count unique observations.
