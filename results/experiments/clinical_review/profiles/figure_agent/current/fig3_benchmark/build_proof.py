"""Proof of the new Fig. 3, Table 2 and TimeXer rows inside a copy of the current article.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/fig3_benchmark/build_proof.py --part 1

Copies `profiles/revision` to a temporary folder, applies `revise.py`, compiles the article and
the supplement in parallel and writes to `proof/`: both documents, the pages of Fig. 3 and
Tables 1 and 2 in colour and greyscale, a list of every changed line and `build_check.json`.
Stops on an overfull box, an undefined reference, a figure taller than its page or a display
number that differs between the two documents. Never writes to `profiles/revision`.
"""

import argparse
import difflib
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import revise

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[2] / "revision"
PROOF = HERE / "proof"  # part 1 goes to proof/part1, both parts together to proof/part2
PAGES = {"fig:benchmark": "figure3", "tab:benchmark": "table1", "tab:calendar": "table2"}
PAGES |= {"fig:sources": "figure5"}
PANELS = ["benchmark_crps", "benchmark_mae", "benchmark_placeholder"]


def run(cmd, cwd):
    r = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    assert r.returncode == 0, " ".join(map(str, cmd)) + "\n" + r.stdout[-3000:]
    return r.stdout


def compile_document(work, job):
    latex = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", job]
    run(latex, work)
    if job == "main":
        assert "Warning--" not in run(["bibtex", job], work)
    for _ in range(3):
        run(latex, work)
    log = (work / f"{job}.log").read_text(errors="replace")
    keys = ("Overfull", "undefined", "multiply defined", "Float too large", "Warning:")
    bad = [x for x in log.splitlines() if any(k in x for k in (*keys, "missing panel"))]
    assert not bad, job + "\n" + "\n".join(bad)


def page_of(work, job, label):
    aux = (work / f"{job}.aux").read_text()
    m = re.search(r"\\newlabel\{" + re.escape(label) + r"\}\{\{(\d+)\}\{(\d+)\}", aux)
    return int(m.group(1)), int(m.group(2))


def export(pdf, number, stem):
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    writer.add_page(PdfReader(pdf).pages[number - 1])
    page, grey = PROOF / f"{stem}_page.pdf", PROOF / f"{stem}_page_grey.pdf"
    writer.write(page)
    gs = ["gs", "-q", "-dNOPAUSE", "-dBATCH"]
    colour = ["-sColorConversionStrategy=Gray", "-dProcessColorModel=/DeviceGray"]
    run([*gs, "-sDEVICE=pdfwrite", *colour, f"-sOutputFile={grey}", str(page)], PROOF)
    smooth = ["-r200", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4"]
    for src, dev in ((page, "png16m"), (grey, "pnggray")):
        out = f"-sOutputFile={src.with_suffix('.png')}"
        run([*gs, f"-sDEVICE={dev}", *smooth, out, str(src)], PROOF)


def changes(old, new):
    return "\n".join(
        x
        for x in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
        if not x.startswith(("---", "+++"))
    )


def revised(job, tex, part):
    """Part 1 unless the article already has it, then part 2 if asked for."""
    if "\\DisplayNumber{tab:calendar}{2}" not in tex:
        tex = {"main": revise.main_part1, "supplements": revise.supplement_part1}[job](tex)
    if part == 2:
        tex = {"main": revise.main_part2, "supplements": revise.supplement_part2}[job](tex)
    return tex


def main(part):
    global PROOF
    PROOF = PROOF / f"part{part}"
    PROOF.mkdir(exist_ok=True, parents=True)
    sources = {}
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(4) as pool:
        works, lists = {}, {}
        for job in ["main", "supplements"]:
            work = works[job] = Path(folder) / job
            shutil.copytree(REVISION / "figures", work / "figures")
            for f in [*REVISION.glob("*.bib"), *REVISION.glob("*.bst")]:
                shutil.copyfile(f, work / f.name)
            for name in PANELS:
                shutil.copyfile(HERE / f"out/{name}.pdf", work / f"figures/{name}.pdf")
            raw = (REVISION / f"{job}.tex").read_text()
            sources[f"{job}.tex"] = hashlib.sha256(raw.encode()).hexdigest()
            tex = revised(job, raw, part)
            (work / f"{job}.tex").write_text(tex)
            (PROOF / f"{job}_proof.tex").write_text(tex)
            (PROOF / f"{job}_changes.diff").write_text(changes(raw, tex))
            lists[job] = re.findall(r"\\DisplayNumber\{([^}]+)\}\{(\d+)\}", tex)
        bib = works["main"] / "references.bib"
        if "{timexer," not in bib.read_text():
            bib.write_text(revise.bibliography(bib.read_text()))
        assert lists["main"] == lists["supplements"]
        list(pool.map(lambda j: compile_document(works[j], j), works))
        found = {}
        for job in works:
            shutil.copyfile(works[job] / f"{job}.pdf", PROOF / f"{job}_proof.pdf")
        jobs = []
        for label, stem in PAGES.items():
            number, page = page_of(works["main"], "main", label)
            assert dict(lists["main"])[label] == str(number)
            found[stem] = dict(number=number, page=page)
            jobs.append(pool.submit(export, PROOF / "main_proof.pdf", page, stem))
        for j in jobs:
            j.result()
    check = dict(revision_sha256=sources, displays=found)
    (PROOF / "build_check.json").write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=[1, 2], required=True)
    main(parser.parse_args().part)
