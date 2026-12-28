"""Redraw the Figure 1 panels and set them in a working copy of the article at print size.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/framework/figure1/build_proof.py

1. Runs the five panel scripts (``out/``).
2. Copies ``profiles/revision`` (tex, bib, bst, figure PDFs) to a temporary folder, adds the new
   panels and replaces only the panel rows of the ``fig:framework`` float. The caption is replaced
   by a placeholder of the same height as the current one (the manuscript writer drafts the new
   caption), so the page shows the room left for it. The active article is never written.
3. Compiles with pdfLaTeX and BibTeX and checks: no missing panel, no overfull box, Figure 1 on
   page 3 and the same page count as the current article.
4. Writes ``proof/main.pdf`` (the working copy), ``proof/page3.pdf`` (the new page alone, A4 at
   print size) and ``proof/page3_current_vs_proof.pdf`` (current page 3 left, proof right, on one
   A3 landscape sheet at 100 %), plus PNG renders in ``proof/``.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[2] / "revision"
PROOF = HERE / "proof"
PANELS = ["fig1a_cohort", "fig1b_dates", "fig1c_fortnight", "fig1d_forecast", "fig1e_score"]
NEW_ROWS = (
    "\\panelrow{\\panel{a}{fig1a_cohort}\\hfill\\panel{b}{fig1b_dates}}\n"
    "\\panelrow{\\panel{c}{fig1c_fortnight}}\n"
    "\\panelrow{\\panel{d}{fig1d_forecast}}\n"
    "\\panelrow{\\panel{e}{fig1e_score}}\n"
)
OLD_ROWS = re.compile(r"(\\panelrow\{\\panel\{[a-e]\}\{meta_framework_[a-e]\}.*\}\n)+")
CAPTION = re.compile(
    r"(\\caption\{\\textbf\{From half-hourly meter readings.*?\}\n\\label\{fig:framework\})", re.S
)
PLACEHOLDER = (
    "\\caption{\\textbf{Caption reserved for the manuscript writer.}"
    "\\newline\\rule{0pt}{%s}}\n\\label{fig:framework}"
)
CAPTION_HEIGHT = "41mm"  # about the height of the current caption (nine lines at 11 pt)


def run(cmd, cwd):
    r = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    if r.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stdout[-3000:])
    return r.stdout


def pages(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(pdf).pages)


def compile_tex(work: Path, job: str, bib: bool = True):
    latex = [
        "pdflatex",
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        job + ".tex",
    ]
    run(latex, work)
    if bib:
        run(["bibtex", job], work)
    for _ in range(2):
        run(latex, work)
    return (work / f"{job}.log").read_text(errors="replace")


def figure_page(log_aux: str) -> int:
    """Page of fig:framework from the .aux (\\newlabel{fig:framework}{{1}{3}...})."""
    return int(re.search(r"\\newlabel\{fig:framework\}\{\{[^}]*\}\{(\d+)\}", log_aux).group(1))


def main():
    py = sys.executable
    for name in PANELS:
        run([py, str(HERE / f"{name}.py")], HERE)
    PROOF.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf"):
            for src in REVISION.glob(pattern):
                dest = work / src.relative_to(REVISION)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for name in PANELS:
            shutil.copyfile(HERE / "out" / f"{name}.pdf", work / "figures" / f"{name}.pdf")
        tex = (work / "main.tex").read_text()
        tex, n = OLD_ROWS.subn(NEW_ROWS.replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "panel rows of fig:framework not found"
        tex, n = CAPTION.subn((PLACEHOLDER % CAPTION_HEIGHT).replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "caption of fig:framework not found"
        (work / "main.tex").write_text(tex)
        log = compile_tex(work, "main")
        bad = [ln for ln in log.splitlines() if "Overfull" in ln or "missing panel" in ln]
        assert not bad, "\n".join(bad)
        page = figure_page((work / "main.aux").read_text())
        assert page == 3, f"Figure 1 moved to page {page}"
        n_new, n_old = pages(work / "main.pdf"), pages(REVISION / "main.pdf")
        assert n_new == n_old, (n_new, n_old)
        shutil.copyfile(work / "main.pdf", PROOF / "main.pdf")

        sheet = work / "sheet.tex"
        sheet.write_text(
            "\\documentclass{article}\n\\usepackage[a3paper,landscape,margin=0mm]{geometry}\n"
            "\\usepackage{pdfpages}\n\\begin{document}\n"
            f"\\includepdfmerge[nup=2x1,noautoscale=true,delta=0 0]{{{REVISION / 'main.pdf'},3,main.pdf,3}}\n"
            "\\end{document}\n"
        )
        compile_tex(work, "sheet", bib=False)
        shutil.copyfile(work / "sheet.pdf", PROOF / "page3_current_vs_proof.pdf")
        single = work / "single.tex"
        single.write_text(
            "\\documentclass{article}\n\\usepackage[a4paper]{geometry}\n\\usepackage{pdfpages}\n"
            "\\begin{document}\n\\includepdf[pages=3,noautoscale=true]{main.pdf}\n\\end{document}\n"
        )
        compile_tex(work, "single", bib=False)
        shutil.copyfile(work / "single.pdf", PROOF / "page3.pdf")
    for name, pdf in (
        ("page3", "page3.pdf"),
        ("page3_current_vs_proof", "page3_current_vs_proof.pdf"),
    ):
        run(
            [
                "gs",
                "-q",
                "-dNOPAUSE",
                "-dBATCH",
                "-sDEVICE=png16m",
                "-r150",
                f"-sOutputFile={PROOF / (name + '.png')}",
                str(PROOF / pdf),
            ],
            HERE,
        )
    print(f"Figure 1 on page {page}; {n_new} pages; proof in {PROOF}")


if __name__ == "__main__":
    main()
