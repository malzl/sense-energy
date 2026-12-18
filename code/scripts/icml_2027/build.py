"""Build the single submission PDF from the source delivery and public inputs."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pilot_inputs import paths

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = ROOT / "paper"
OUT = ROOT / "results/experiments/icml_2027"
SOURCES = ["sense", "noaa", "uci", "regional"]


def run(cmd, cwd=ROOT, **kw):
    print("Running", *cmd, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, **kw)


def analysis(name, *args):
    run([sys.executable, "-B", str(HERE / (name + ".py")), *args])


def inputs():
    os.environ.update({k: str(p) for k, p in paths().items()})
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        ARROW_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
    )
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/sense_revisions_mpl")


def ensure_development_results():
    from rebuild_pilots import JOBS

    pending = []
    for name in JOBS:
        if name == "alternate":
            needed = [
                OUT / f"alternate_{suffix}{s}.csv"
                for suffix in ("", "audit_")
                for s in ("sense", "uci")
            ]
        else:
            task, src, seed = name.split("-")
            labels = {"origins": ["origins", "audit"], "dose": ["fixed"]}.get(task, [task])
            needed = [OUT / f"{tag}_{src}_{seed}_0.0001.csv" for tag in labels]
        if not all(p.is_file() for p in needed):
            pending.append(name)
    if pending:
        analysis(
            "rebuild_pilots",
            "--out",
            str(OUT),
            "--jobs",
            os.getenv("PILOT_JOBS", "2"),
            "--only",
            *pending,
        )
    run_sensitivity()
    pending = [s for s in ("sense", "uci") if not (OUT / f"aligned_{s}.csv").exists()]
    if pending:
        analysis("aligned", "--jobs", os.getenv("SENSITIVITY_JOBS", "3"), "--sources", *pending)


def run_sensitivity():
    pending = [s for s in ("sense", "uci") if not (OUT / f"sparse_{s}.csv").exists()]
    with ThreadPoolExecutor(max_workers=min(3, int(os.getenv("PILOT_JOBS", "2")))) as pool:
        jobs = []
        if pending:
            jobs.append(
                pool.submit(
                    analysis,
                    "sparse",
                    "--jobs",
                    os.getenv("SENSITIVITY_JOBS", "3"),
                    "--sources",
                    *pending,
                )
            )
        for src in ("sense", "uci"):
            if not (OUT / f"crop_contrasts_{src}.csv").exists():
                jobs.append(pool.submit(analysis, "crop_contrasts", "--source", src))
        for job in jobs:
            job.result()


def ensure_results():
    analysis("pilot_inputs")
    analysis("noaa")
    todo = [s for s in SOURCES if not (OUT / "evaluation" / (s + ".json")).is_file()]
    # Each source writes to distinct files. Default to serial execution on smaller hosts.
    jobs = max(1, min(5, int(os.getenv("SOURCE_JOBS", "1"))))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        runs = [pool.submit(analysis, "confirm", s) for s in todo]
        runs.append(pool.submit(ensure_development_results))
        for job in runs:
            job.result()
    analysis("verify_results")
    if not all((OUT / "model_selection" / f"{s}.csv").exists() for s in ("sense", "uci")):
        analysis("model_comparison")
    for name, prefix in [("chronos3_transfer", "chronos3"), ("chronos3_reference", "reference3")]:
        missing = [s for s in ("sense", "uci") if not (OUT / f"{prefix}_{s}.csv").exists()]
        if missing:
            python = os.environ.get(
                "CHRONOS3_PYTHON", str(Path.home() / "fm-envs/chronos3/bin/python")
            )
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH="")
            run([python, "-Bu", str(HERE / f"{name}.py"), "--sources", *missing], env=env)


def compile_pdf():
    with tempfile.TemporaryDirectory(prefix="icml27tex_") as folder:
        tmp = Path(folder)
        env = dict(os.environ, BIBINPUTS=str(PAPER) + os.pathsep, BSTINPUTS=str(PAPER) + os.pathsep)
        tex = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory=" + folder,
            "main.tex",
        ]

        def step(cmd, directory):
            res = subprocess.run(
                cmd, cwd=directory, env=env, capture_output=True, text=True, errors="replace"
            )
            if res.returncode:
                raise RuntimeError(res.stdout[-2100:] + res.stderr[-1000:])

        step(tex, PAPER)
        step(["bibtex", "main"], tmp)
        for _ in range(3):
            step(tex, PAPER)
        log = (tmp / "main.log").read_text(errors="replace")
        bad = [
            s
            for s in log.splitlines()
            if "Overfull" in s or "undefined" in s or "multiply defined" in s
        ]
        if bad:
            raise RuntimeError("\n".join(bad))
        shutil.copyfile(tmp / "main.pdf", PAPER / "main.pdf")
    analysis("anonymity")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--typeset-only", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    opt = parser.parse_args()
    inputs()
    if not opt.typeset_only:
        ensure_results()
        analysis("plots")
        analysis("tables")
    if not opt.analysis_only:
        compile_pdf()


if __name__ == "__main__":
    main()
