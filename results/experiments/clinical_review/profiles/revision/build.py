"""Build the Nature Communications article and the separate supplementary materials."""

import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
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


def main(overleaf=False):
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        files = {"main.tex", "supplements.tex", "naturemagnourl.bst", "references.bib"}
        displays = []
        for job in JOBS:
            path = HERE / (job + ".tex")
            content = "\n".join(
                line for line in path.read_text().splitlines() if not line.lstrip().startswith("%")
            )
            displays.append(dict(re.findall(r"\\DisplayNumber\{([^}]+)\}\{(\d+)\}", content)))
            for name in re.findall(r"\\panel(?:\[[^]]*\])?\{[^}]*\}\{([^}]+)\}", content):
                files.add(f"figures/{name}.pdf")
            files.update(
                re.findall(r"\\includegraphics(?:\[[^]]*\])?\{(figures/[\w.-]+\.pdf)\}", content)
            )
        if displays[0] != displays[1]:
            raise ValueError("Figure or table numbering differs between article and supplement")
        if overleaf:
            files.update(
                {
                    "README.md",
                    "supplementary_data_1.csv",
                    "supplementary_data_2.csv",
                    "supplementary_data_3.csv",
                    "supplementary_data_4.csv",
                }
            )
        (work / "figures").mkdir()
        for name in files:
            shutil.copyfile(HERE / name, work / name)
        for job in JOBS:
            compile_document(work, job)
        for job in JOBS:
            shutil.copyfile(work / f"{job}.pdf", HERE / f"{job}.pdf")
        if overleaf:
            archive = "nhs_hospital_forecasting_overleaf.zip"
            with zipfile.ZipFile(work / archive, "w", zipfile.ZIP_DEFLATED) as z:
                for name in sorted(files):
                    z.write(work / name, name)
            shutil.copyfile(work / archive, HERE / archive)
            print(f"Packaged {len(files)} source files in {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overleaf", action="store_true", help="Package the sources used to build both PDFs"
    )
    main(parser.parse_args().overleaf)
