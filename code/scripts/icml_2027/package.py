"""Assemble the anonymous review ZIP locally. Never collect data or run fits."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = HERE.relative_to(ROOT).as_posix()
ARCHIVE = ROOT / "results/experiments/icml_2027/code.zip"
# Allowlist only. Do not copy a directory, previous builds or manuscript files.
MODULES = [
    "aligned",
    "alternate",
    "chronos3_reference",
    "chronos3_transfer",
    "confirm",
    "contrast",
    "crop_contrasts",
    "crops",
    "dose",
    "experiments",
    "exposure",
    "model_comparison",
    "noaa",
    "origins",
    "pilot_inputs",
    "plots",
    "raw_sense",
    "rebuild_pilots",
    "sparse",
    "split",
    "tables",
    "test_design",
    "test_origins",
    "test_randomisation",
    "trials",
    "uci",
    "verify_results",
    "withheld",
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def omit(src, start, stop=None):
    a = src.index(start)
    b = src.index(stop, a) if stop else len(src)
    return src[:a] + src[b:]


def review_source(name):
    """Make review-only edits to a memory copy. Leave the research tree untouched."""
    s = (HERE / f"{name}.py").read_text(encoding="utf-8")
    if name == "split":
        s = omit(s, "OLD = ", "FIRST = ")
        s = omit(s, "def build(", "def public_digest(")
        s = omit(s, "def previous(")
    elif name == "trials":
        s = s.replace("FIRST, LAST, OLD, build, digest, reserved", "FIRST, reserved")
        s = omit(s, "def sense_inventory(", "def make(")
        s = omit(s, 'if __name__ == "__main__":')
    elif name == "experiments":
        # All SENSE paths in this distribution start at the original file.
        s = s.replace("FIRST, LAST, OLD, PUBLIC", "FIRST, LAST, PUBLIC")
        s = s.replace("from concurrent.futures import ProcessPoolExecutor\n", "")
        s = omit(s, "        else:\n            f = np.load(", "        keep = ")
        s = s.replace(
            "        if raw:\n            from raw_sense import load\n\n            dates, y, roster = load()",
            "        from raw_sense import load\n\n        dates, y, roster = load()",
        )
        s = omit(s, "def collect(")
    elif name == "raw_sense":
        s = s.replace("import hashlib\n", "import hashlib\nimport os\n")
        s = omit(s, "RAW = (", "RAW_SHA256 = ")
        s = s.replace(
            "RAW_SHA256 = ",
            'RAW = Path(os.getenv("SENSE_RAW", "private/sense.parquet")).expanduser()\nRAW_SHA256 = ',
        )
    elif name == "test_design":
        s = s.replace("import pandas as pd\n", "")
        s = s.replace("from headroom import base\n", "").replace(
            "member_crps, valid", "member_crps"
        )
        s = omit(s, "def test_issue_invariance(", "def test_public_schedule(")
    elif name == "pilot_inputs":
        s = s.replace("~/.cache/sense-icml27", "inputs")
    elif name == "noaa":
        s = s.replace(
            'CACHE = Path("/tmp/sense-icml27-noaa")',
            'CACHE = Path(os.getenv("PILOT_INPUTS", "inputs")).expanduser() / "noaa"',
        )
        s = s.replace("import json\n", "import json\nimport os\n")
    elif name == "model_comparison":
        s = s.replace(
            "from trials import bank, make",
            "from scope import DEVELOPMENT\nfrom trials import bank, make",
        )
        s = s.replace('for s in ("sense", "uci")', "for s in DEVELOPMENT")
    elif name == "exposure":
        s = s.replace("/tmp/sense-icml27-bolt", "inputs/bolt")
    elif name == "uci":
        s = s.replace("/tmp/icml-iv-public/uci.zip", "inputs/uci.zip")
    elif name == "alternate":
        s = omit(s, "To reproduce the run,", "This script runs offline")
        s = s.replace("/tmp/sense-icml27-ttm/model", "inputs/ttm")
        s = s.replace('for source in ["sense", "uci"]:', "for source in DEVELOPMENT:")
        s = s.replace(
            "from sklearn.metrics import",
            "from scope import DEVELOPMENT\nfrom sklearn.metrics import",
        )
    elif name == "rebuild_pilots":
        s = s.replace(
            "from pilot_inputs import check, paths",
            "from pilot_inputs import check, paths\nfrom scope import DEVELOPMENT",
        )
        s = s.replace('for source in ("sense", "uci")', "for source in DEVELOPMENT")
        s = s.replace(
            'if any(job == "alternate" or "-sense-" in job for job in jobs):',
            'if "sense" in DEVELOPMENT and any(job == "alternate" or "-sense-" in job for job in jobs):',
        )
        s = s.replace('CUDA_VISIBLE_DEVICES="0"', 'CUDA_VISIBLE_DEVICES=""')
        s = s.replace("INPUTS.md", "README.md").replace(
            "both sources, seed", "selected sources, seed"
        )
    elif name == "verify_results":
        s = s.replace('SOURCES = ("sense", "uci", "noaa")\n', "")
        s = s.replace("from split import", "from scope import PANELS as SOURCES\nfrom split import")
        s = s.replace(
            "for src, r in manifest.items():",
            'for src in (*SOURCES, "regional"):\n        r = manifest[src]',
        )
        s = s.replace(
            "Compare to the independent record saved after the first evaluation.",
            "Compare review input hashes and original population and CSV hashes.",
        )
        s = s.replace(
            "Exact match to the original evaluation record.",
            "Review inputs and selected original population and CSV hashes match.",
        )
    elif name == "plots":
        s = s.replace("import os\n", "")
        s = s.replace(
            'os.environ.setdefault("MPLCONFIGDIR", "/tmp/sense_revisions_mpl")\nimport matplotlib',
            "import matplotlib\nfrom scope import DEVELOPMENT, PANELS",
        )
        s = s.replace('ROOT / "paper/figures"', 'ROOT / "figures"')
        s = s.replace("plt.subplots(1, 3,", "plt.subplots(1, len(PANELS),")
        s = s.replace(
            "zip(axes, LABELS.items(), strict=True)",
            "zip(axes, ((p, LABELS[p]) for p in PANELS), strict=True)",
        )
        s = s.replace("plt.subplots(1, 2,", "plt.subplots(1, len(DEVELOPMENT),")
        s = s.replace(
            'zip(axes, ["sense", "uci"], strict=True)',
            "zip(np.atleast_1d(axes), DEVELOPMENT, strict=True)",
        )
        s = s.replace(
            "axes[0].get_legend_handles_labels()",
            "np.atleast_1d(axes)[0].get_legend_handles_labels()",
        )
    elif name == "tables":
        s = (
            '"""Emit standalone LaTeX table blocks from the selected aggregate CSVs."""\n\n'
            + s[s.index("from __future__") :]
        )
        s = s.replace("import argparse\n", "").replace("import re\n", "")
        s = s.replace('PANELS = ("sense", "uci", "noaa")\n', "")
        s = s.replace(
            "from statistics import stdev",
            "from statistics import stdev\n\nfrom scope import DEVELOPMENT, PANELS",
        )
        s = s.replace('PAPER = ROOT / "paper"\n', "")
        s = s.replace('for src in ("sense", "uci"):', "for src in DEVELOPMENT:")
        s = omit(s, "def replace(")
        s += 'if __name__ == "__main__":\n    for key, table in generate().items():\n        table.preview(key)\n'
    s = s.rstrip() + "\n"
    compile(s, name + ".py", "exec")
    return s.encode()


SCOPE = '''"""The public workflow omits SENSE inputs and report panels."""
import os

DEVELOPMENT = ("uci",) if os.getenv("PUBLIC_ONLY", "1") == "1" else ("sense", "uci")
PANELS = (*DEVELOPMENT, "noaa")
'''


RUNNER = '''"""Run missing comparisons offline, without distributing observations."""
import os
import subprocess
import sys
from pathlib import Path

from pilot_inputs import paths

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results/experiments/icml_2027"


def run(script, *args, **kwargs):
    subprocess.run([sys.executable, "-B", str(HERE / (script + ".py")), *args],
                   cwd=ROOT, check=True, **kwargs)


def main(target):
    mode, _, action = target.partition("-")
    if mode not in ("public", "full") or action not in ("", "exact", "report", "verify"):
        raise ValueError("Use the Makefile targets")
    os.environ.update({k: str(v) for k, v in paths().items()})
    os.environ["PUBLIC_ONLY"] = "1" if mode == "public" else "0"
    from rebuild_pilots import JOBS
    from scope import DEVELOPMENT, PANELS

    if not action:
        if mode == "full":
            from raw_sense import RAW
            if not RAW.is_file():
                raise SystemExit("Set SENSE_RAW to the authorised SENSE file")
        run("pilot_inputs")
        run("noaa")
        for src in (*PANELS, "regional"):
            if not (OUT / "evaluation" / (src + ".json")).is_file():
                run("confirm", src)
        for job in JOBS:
            if job == "alternate":
                needed = [f"alternate_{tag}{src}.csv"
                          for tag in ("", "audit_") for src in DEVELOPMENT]
            else:
                script, src, seed = job.split("-")
                labels = {"origins": ["origins", "audit"], "dose": ["fixed"]}.get(script, [script])
                needed = [f"{label}_{src}_{seed}_0.0001.csv" for label in labels]
            if not all((OUT / name).is_file() for name in needed):
                run("rebuild_pilots", "--out", str(OUT), "--only", job, "--jobs", "1")
        for src in DEVELOPMENT:
            if not (OUT / f"crop_contrasts_{src}.csv").is_file():
                run("crop_contrasts", "--source", src)
            if not (OUT / f"sparse_{src}.csv").is_file():
                run("sparse", "--sources", src, "--jobs", os.getenv("SENSITIVITY_JOBS", "3"))
            if not (OUT / f"aligned_{src}.csv").is_file():
                run("aligned", "--sources", src, "--jobs", os.getenv("SENSITIVITY_JOBS", "3"))
        if not all((OUT / "model_selection" / f"{s}.csv").is_file() for s in DEVELOPMENT):
            run("model_comparison")
        for name,prefix in [("chronos3_transfer","chronos3"),("chronos3_reference","reference3")]:
            remaining=[s for s in DEVELOPMENT if not (OUT/f"{prefix}_{s}.csv").exists()]
            if remaining:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",PYTHONPATH="")
                subprocess.run([os.environ["CHRONOS3_PYTHON"], "-Bu", str(HERE/f"{name}.py"),
                                "--sources", *remaining],cwd=ROOT,check=True,env=env)
    if action in ("verify", "exact"):
        run("verify_results", *(["--exact"] if action == "exact" else []))
    else:
        run("plots")  # also verifies the primary comparisons
        tables = subprocess.check_output([sys.executable, "-B", str(HERE / "tables.py")], cwd=ROOT)
        (ROOT / "tables.tex").write_bytes(tables)


if __name__ == "__main__":
    main(sys.argv[1])
'''


MAKEFILE = """PYTHON ?= python3
P := code/scripts/icml_2027
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 1
export ARROW_NUM_THREADS := 2
export HF_HUB_OFFLINE := 1
export HF_HUB_DISABLE_TELEMETRY := 1

.PHONY: help fetch check test public full public-exact full-exact public-report full-report public-verify full-verify
help:
\t@echo 'See README.md. Prepare dependencies, then make test, make fetch, make public or make full.'
check:
\tsha256sum -c SHA256SUMS
test: check
\t$(PYTHON) -B -m pytest -q -p no:cacheprovider $(P)
fetch: check
\t$(PYTHON) -B $(P)/pilot_inputs.py --download
\t$(PYTHON) -B $(P)/noaa.py --fetch
public full public-exact full-exact public-report full-report public-verify full-verify: check
\t$(PYTHON) -B $(P)/review.py $@
"""


REQUIREMENTS = """numpy==2.5.3
pandas==2.3.3
pyarrow==25.0.1
scipy==1.18.1
scikit-learn==1.9.0
transformers==5.16.1
chronos-forecasting==2.3.1
accelerate==1.14.0
einops==0.8.2
huggingface-hub==1.30.0
safetensors==0.8.0
tokenizers==0.23.2
matplotlib==3.11.1
pytest==9.1.1
"""

README = """# Forecast revisions under controlled training exposure

All commands use the directory containing this file. This archive contains
source, software versions and checksums. It contains no observations, fitted
weights or score files. The public workflow never requires clinical access.

## Environment

Use Linux with GNU Make, sha256sum and CPython 3.13. The reported fits used
3.13.13 and CPU operators in PyTorch 2.5.1+cu121. The commands below request
the CPU build. Differences between CPU kernels, software builds or thread
counts can affect the fits. Keep Python assertions enabled.

~~~sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements.txt
python -m pip install --only-binary=:all: --no-deps granite-tsfm==0.3.12
make test
~~~

The last wheel supplies only the TinyTimeMixer model classes used here.
The separate install avoids pulling in other applications and dependencies.
The tests use synthetic observations. They cover assignment, timing, masks,
scores, shift and crop schedules and whole-model comparisons.

## Additional Chronos-3 experiment

The second probabilistic model uses a separate environment and a CUDA device.
The reference run uses physical GPU 0 on an NVIDIA A100 with 40 GB of memory.
Only this experiment requires the second interpreter. Install the matching
CUDA build of PyTorch for the machine. Populate the local Hugging Face cache
before the offline run. No clinical observations are needed for this step.

~~~sh
python3.12 -m venv .venv-c3
export CHRONOS3_PYTHON="$PWD/.venv-c3/bin/python"
"$CHRONOS3_PYTHON" -m pip install torch==2.15.0 triton==3.9.0 chronos-forecasting==3.0.0 transformers==5.26.0 accelerate==1.16.0 numpy==2.5.5 pandas==3.1.2 pyarrow==26.0.1
"$CHRONOS3_PYTHON" -c 'from huggingface_hub import snapshot_download; snapshot_download("amazon/chronos-3-base",revision="82143e8cca0640097599f53020829e66423e1f20",allow_patterns=["config.json","model.safetensors"])'
~~~

The script uses the default cache at ~/.cache/huggingface/hub. It trains
the model with the native quantile loss through the model forward method.
This is a custom experiment. The release does not provide pipeline
fine-tuning. The script tests CUDA graph and ordinary updates on synthetic
inputs, restores all parameters and optimiser state before each fit, then
retains only aggregate score tables. The scores use 103 quantiles with
weights given by adjacent quantile midpoints. The daily total is divided
by 48 for comparability with the single step score.

## Public workflow

~~~sh
make fetch
make public
make public-exact
~~~

Only **fetch** downloads study inputs. It obtains the public model files,
electricity archives and weather files over HTTPS and checks their digests.
The other Make targets can run offline. To use an external directory, export
PILOT_INPUTS before running any commands. The default is inputs/ under this
directory. To work offline, transfer that verified directory and prepare
the same software environment on the analysis machine.

The Python files are in code/scripts/icml_2027. See pilot_inputs.py for
source URLs, file hashes, alternate input paths and pinned revisions of
Chronos-Bolt Tiny, IBM Granite TinyTimeMixer R2 and AutoGluon fev_datasets
(ENTSO-E and ERCOT). The customer archive is
[UCI ElectricityLoadDiagrams20112014](https://doi.org/10.24432/C58C86).
The file noaa_manifest.json identifies the 64 public station files from
[NOAA GHCNh](https://registry.opendata.aws/noaa-ghcnh/). If any file has
changed, obtain the matching archived version before continuing.

## Additional clinical analysis

Use the [NHS consumption dataset](https://data.sdr-sense.org.uk/datasets/nhs_energy_consumption)
page to request access for the intended project. The
[SENSE access guidance](https://www.sdr-sense.org.uk/faqs) describes the
review and current UK eligibility restriction. Access is subject to approval.
In an authorised environment, set SENSE_RAW to the absolute path of the
original Parquet delivery through 8 May 2026. Run **make full**, followed by
**make full-exact**. The full workflow includes all public sources. The
reader checks the delivery and reconstructed panel hashes. A revised delivery
may fail these checks. Keep data and derived material within the conditions
of the applicable agreement and follow its output review process.

## Reproduction and checks

The runner uses CPU and runs missing comparisons. Allow several hours.
The primary fits use three parallel plans. Set SENSITIVITY_JOBS=1 to run
the whole-model sensitivity fits serially. Use a fresh extraction for an
independent run. Completed files are reused, and a partial primary record
can block a retry. Avoid mixing outputs from different builds.

* confirm.py writes the primary CRPS, component, plan, frozen, transfer
  and exploratory diagnostic tables to results/experiments/icml_2027/evaluation.
  It also writes population, source and CSV checksums per comparison.
* rebuild_pilots.py runs exposure, dose, crops, origins, withheld and
  alternate on the earlier samples. crop_contrasts.py checks the repeated
  endpoints against crops before computing paired effects. sparse.py fits
  whole-model exposure policies. These CSVs are one directory above evaluation.
* The report writes figures/*.pdf and tables.tex, a set of LaTeX tabular
  blocks for use with booktabs. Public reports omit clinical rows and panels.
  The most recent report replaces these report files. Use **make public-report**
  or **make full-report** to regenerate them from completed aggregates.
* **make public-verify** and **make full-verify** check primary record
  integrity, analysis identities and stated sign patterns. A discrepancy
  raises an error and does not change the estimates. The **-exact** targets
  additionally compare the selected case counts, case hashes and all primary
  CSV bytes with the original aggregate record. They do not compare pilot CSVs
  or figure bytes. Inspect any differences in the retained aggregate files.

TEST_LOCK.md and ANALYSIS_PLAN.md are review summaries created for this
archive. The copies of the scripts use portable input paths, omit unused
cache readers and support reports limited to public sources. record.json
retains the original aggregate populations and output digests and binds
inputs to these review copies. An exact match does not establish identity
with the private source tree or the original planning documents.
SHA256SUMS covers the distributed files except itself.
"""

PLAN = """# Review summary of the retrospective comparison

For each scheduled target, independently assign one permutation of four
examples across four copies of Chronos-Bolt Tiny. Cross the target versus
disjoint labels with the early versus late training origin. Both forecast
origins score the same outcomes. Training uses the native masked quantile
loss and all parameters. The common shuffle seed is 3701 and the assignment
seeds are 137, 269 and 521. Compare passes 1, 4 and 16, with 16 primary.

Let R be the early CRPS minus the late CRPS. At each training origin take
R for the prior labels minus R for the target labels. The primary contrast C
is this difference for early training minus the difference for late training.
Average within series and then equally across series. The intervals use
3,999 paired positive exponential draws over groups and calendar blocks,
conditional on the trained forecasts. The deliberate exposures measure
changes under these interventions. They do not estimate ordinary deployment
accuracy or the overlap rate of an existing checkpoint.
"""


def files():
    data = {f"{CODE}/{key}.py": review_source(key) for key in MODULES}
    data[f"{CODE}/noaa_manifest.json"] = (HERE / "noaa_manifest.json").read_bytes()
    if sha(data[f"{CODE}/noaa_manifest.json"]) not in data[f"{CODE}/noaa.py"].decode():
        raise ValueError("Check NOAA manifest binding")

    # Read the frozen provenance, check it, then bind only the in-memory
    # review copy to the files reviewers receive. Preserve output hashes.
    record = json.loads((HERE / "record.json").read_text())
    lock = [
        "# Review case bindings",
        "",
        "SHA-256 digests of the eligible case indices or regional schedule.",
        "See trials.py, split.py and noaa.py for the encodings.",
        "",
    ]
    for key in ("sense", "uci", "noaa", "regional"):
        row = record[key]["records"][0]
        lock.append(f"* {key} {row.get('hash') or row['schedule']}")
    data.update(
        {
            "TEST_LOCK.md": ("\n".join(lock) + "\n").encode(),
            "ANALYSIS_PLAN.md": PLAN.encode(),
            "README.md": README.encode(),
            "requirements.txt": REQUIREMENTS.encode(),
            "Makefile": MAKEFILE.encode(),
            f"{CODE}/scope.py": SCOPE.encode(),
            f"{CODE}/review.py": RUNNER.encode(),
        }
    )
    for name, old in record["inputs"].items():
        rel = name if name.endswith(".md") else f"{CODE}/{name}.py"
        if sha((ROOT / rel).read_bytes()) != old:
            raise ValueError(f"Original record mismatch for {name}")
        record["inputs"][name] = sha(data[rel])
    data[f"{CODE}/record.json"] = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    forbidden = re.compile(
        r"(?i)(?:/home/|/Users/|/tmp/|[A-Z]:\\|hospital_forecast|icml-iv-public|"
        r"DECISION\.md|EXPERIMENTS_LOG|\.git/|\.git@|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
        r"roster\.csv|panel\.npz|cases/d01|\.nhs\.uk|\.ac\.uk)"
    )
    for name, raw in data.items():
        text = raw.decode("utf-8")
        if forbidden.search(text):
            raise ValueError(f"Review blocked for {name}")
        if name.endswith(".py"):
            compile(text, name, "exec")
    data["SHA256SUMS"] = "".join(f"{sha(data[p])}  {p}\n" for p in sorted(data)).encode()
    return data


def main():
    data = files()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, payload in sorted(data.items()):
            # Fixed ZIP metadata excludes local owners, timestamps and host paths.
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, payload, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(stream) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(data):
            raise ValueError("Archive verification failed")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE.write_bytes(stream.getvalue())
    print(ARCHIVE.relative_to(ROOT), len(data), "files", len(stream.getvalue()), "bytes")
    print("SHA256", sha(stream.getvalue()))


if __name__ == "__main__":
    main()
