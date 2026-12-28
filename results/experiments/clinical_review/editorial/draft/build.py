"""Compile both papers and check references across independently built documents."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = ("main", "supplements")


def compile_document(work, job):
    latex = [
        "pdflatex",
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        job + ".tex",
    ]
    commands = [latex]
    if job != "supplements":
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
        for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf"):
            for src in HERE.glob(pattern):
                dest = work / src.relative_to(HERE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for path in work.glob("*.tex"):
            content = "\n".join(
                line for line in path.read_text().splitlines() if not line.lstrip().startswith("%")
            )
            for name in re.findall(r"\\panel(?:\[[^]]*\])?\{[^}]*\}\{([^}]+)\}", content):
                if not (work / "figures" / f"{name}.pdf").exists():
                    raise FileNotFoundError(f"{path.name} requires {name}.pdf")
        for job in JOBS:
            compile_document(work, job)
        # Resolve cross-document references even when each document is built independently.
        labels = {}
        for job in JOBS:
            aux = (work / f"{job}.aux").read_text()
            for key, number in re.findall(r"\\newlabel\{((?:tab|fig):[^}]+)\}\{\{(\d+)\}", aux):
                if key in labels:
                    raise ValueError(f"Duplicate display label in article and supplement: {key}")
                labels[key] = number
        for job in JOBS:
            source = (work / f"{job}.tex").read_text()
            mapping = dict(re.findall(r"\\DisplayNumber\{([^}]+)\}\{(\d+)\}", source))
            if mapping != labels:
                raise ValueError(f"Check {job} display numbers: {mapping.items() ^ labels.items()}")
        print(f"Verified {len(labels)} display labels in both documents")
        for job in JOBS:
            shutil.copyfile(work / f"{job}.pdf", HERE / f"{job}.pdf")


if __name__ == "__main__":
    main()
