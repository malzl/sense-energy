"""Compile the complete manuscript and the separate article and supplement."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = ("main", "journal_order", "supplementary_information")


def compile_document(work, job):
    latex = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        job + ".tex",
    ]
    commands = [latex]
    if job != "supplementary_information":
        commands.append(["bibtex", job])
    for command in commands + [latex] * 3:
        run = subprocess.run(
            command,
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        if run.returncode or "Warning--" in run.stdout:
            raise RuntimeError(f"{job} failed\n{run.stdout[-2500:]}")
    log = (work / f"{job}.log").read_text(errors="replace")
    errors = [
        line
        for line in log.splitlines()
        if any(
            s in line
            for s in (
                "Warning:",
                "Overfull",
                "undefined",
                "multiply defined",
                "has been referenced but",
            )
        )
    ]
    if errors:
        raise RuntimeError(job + "\n" + "\n".join(errors))
    print(next(line for line in log.splitlines() if "Output written on" in line))


def main():
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf", "figures/panels.tex"):
            for src in HERE.glob(pattern):
                dest = work / src.relative_to(HERE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for path in work.glob("*.tex"):
            for name in re.findall(r"\\panel(?:\[[^]]*\])?\{[^}]*\}\{([^}]+)\}", path.read_text()):
                if not (work / "figures" / f"{name}.pdf").exists():
                    raise FileNotFoundError(f"{path.name} requires {name}.pdf")
        # Both separate documents obtain their cross-references from main.aux.
        for job in JOBS:
            compile_document(work, job)
        for job in JOBS:
            shutil.copyfile(work / f"{job}.pdf", HERE / f"{job}.pdf")


if __name__ == "__main__":
    main()
