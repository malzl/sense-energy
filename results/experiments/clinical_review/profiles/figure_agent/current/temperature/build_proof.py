"""In-context proof of the three panels of ``../temperature_brief.md``.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/temperature/build_proof.py

Copies the live article and supplement (``profiles/revision``, never written) to a temporary folder,
changes three panel names and three caption paragraphs there, compiles both documents in parallel and
writes to ``proof/``: the pages of Fig. 1 and Supplementary Figs 2 and 6 in colour and greyscale (PDF
and PNG), both documents, and ``build_check.json`` (sources by SHA-256, page numbers, free height on
the Fig. 1 page). Stops on an overfull box, an undefined reference, a figure taller than its page, a
missing data credit, or any other change to the text. Render the panels first.
"""

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[2] / "revision"
PROOF = HERE / "proof"
CHANGES = {  # document: [(float label, panel letter, old panel, new panel, caption file)]
    "main": [("fig:framework", "d", "fig1d_inputs", "fig1d_temperature", "fig1d")],
    "supplements": [
        ("fig:covariates", "d", "temperature_crps", "temperature_crps_calendar", "supp2d"),
        ("fig:trusts", "b", "changes", "changes_four", "supp6b"),
    ],
}
PAGES = {"fig:framework": "figure1", "fig:covariates": "supp_figure2", "fig:trusts": "supp_figure6"}
CREDITS = [
    "Contains ECMWF open data (CC BY 4.0).",
    "The Oxford Partnership supplied the mobile phone estimates.",
]
SPARE = r"""
\makeatletter
\newcommand{\ReportSpare}{\let\proof@endbox\@endfloatbox
  \def\@endfloatbox{\proof@endbox
    \typeout{FIG1SPARE \the\dimexpr\textheight-\ht\@currbox-\dp\@currbox\relax}}}
\makeatother
"""
PT_MM = 25.4 / 72.27


def run(cmd, cwd):
    r = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    assert r.returncode == 0, " ".join(map(str, cmd)) + "\n" + r.stdout[-3000:]
    return r.stdout


def edit(tex, changes):
    for label, letter, old, new, name in changes:
        at = tex.index(f"\\label{{{label}}}")
        start = tex.rindex("\\begin{figure}", 0, at)
        body = tex[start:at]
        panel = f"{{{letter}}}{{{old}}}"
        assert body.count(panel) == 1, panel
        body = body.replace(panel, f"{{{letter}}}{{{new}}}")
        a = body.index(f"\\newline\\textbf{{{letter}}}, ")
        rest = body.find("\\newline\\textbf{", a + 5)
        b = rest if rest > 0 else body.rindex("}")  # last paragraph: up to the caption's brace
        text = (HERE / f"captions/{name}.tex").read_text().strip()
        if label == "fig:framework":
            assert all(c in body[a:b] and c in text for c in CREDITS), "data credit missing"
        body = body[:a] + text + ("\n" if rest > 0 else "") + body[b:]
        tex = tex[:start] + body + tex[at:]
    return tex


def compile_document(work, job):
    latex = [
        "pdflatex",
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"{job}.tex",
    ]
    run(latex, work)
    if job == "main":
        assert "Warning--" not in run(["bibtex", job], work)
    for _ in range(3):
        run(latex, work)
    log = (work / f"{job}.log").read_text(errors="replace")
    keys = (
        "Overfull",
        "undefined",
        "multiply defined",
        "Float too large",
        "Warning:",
        "missing panel",
    )
    bad = [ln for ln in log.splitlines() if any(k in ln for k in keys)]
    assert not bad, job + "\n" + "\n".join(bad)
    return log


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
    run([*gs, "-sDEVICE=pdfwrite", "-sColorConversionStrategy=Gray", "-dProcessColorModel=/DeviceGray",
         f"-sOutputFile={grey}", str(page)], PROOF)  # fmt: skip
    for src, dev in ((page, "png16m"), (grey, "pnggray")):
        run([*gs, f"-sDEVICE={dev}", "-r200", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
             f"-sOutputFile={src.with_suffix('.png')}", str(src)], PROOF)  # fmt: skip


def main():
    PROOF.mkdir(exist_ok=True)
    source = {}
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(3) as pool:
        works = {}
        for job, changes in CHANGES.items():
            work = works[job] = Path(folder) / job
            (work / "figures").mkdir(parents=True)
            raw = (REVISION / f"{job}.tex").read_bytes()
            source[f"{job}.tex"] = hashlib.sha256(raw).hexdigest()
            for f in [*REVISION.glob("*.bib"), *REVISION.glob("*.bst")]:
                shutil.copyfile(f, work / f.name)
            for f in REVISION.glob("figures/*.pdf"):
                shutil.copyfile(f, work / "figures" / f.name)
            for *_, new, _ in changes:
                shutil.copyfile(HERE / f"out/{new}.pdf", work / f"figures/{new}.pdf")
            tex = edit(raw.decode(), changes)
            (PROOF / f"{job}_proof.tex").write_text(tex)
            if job == "main":  # measuring code only, not part of the returned source
                tex = tex.replace("\\begin{document}", SPARE + "\\begin{document}", 1)
                tex = tex.replace(
                    "\\begin{figure}[p]\n\\thisfloatpagestyle",
                    "\\begin{figure}[p]\n\\ReportSpare\\thisfloatpagestyle",
                    1,
                )
            (work / f"{job}.tex").write_text(tex)
        logs = dict(
            zip(works, pool.map(lambda j: compile_document(works[j], j), works), strict=True)
        )
        spare = float(re.findall(r"FIG1SPARE ([-\d.]+)pt", logs["main"])[-1]) * PT_MM
        figures, jobs = {}, []
        for job, changes in CHANGES.items():
            shutil.copyfile(works[job] / f"{job}.pdf", PROOF / f"{job}_proof.pdf")
            for label, *_ in changes:
                number, page = page_of(works[job], job, label)
                figures[PAGES[label]] = dict(document=job, number=number, page=page)
                jobs.append(pool.submit(export, PROOF / f"{job}_proof.pdf", page, PAGES[label]))
        for j in jobs:
            j.result()
    assert {k: v["number"] for k, v in figures.items()} == {
        "figure1": 1,
        "supp_figure2": 2,
        "supp_figure6": 6,
    }
    check = dict(revision_sha256=source, figures=figures, fig1_spare_mm=round(spare, 1))
    (PROOF / "build_check.json").write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
