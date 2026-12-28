"""Redraw Figure 1 (second proof) and set it in working copies of the article at print size.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/framework/figure1_v2/build_proof.py

1. Runs the four panel scripts (``out/``). ``example_week.py`` is run separately: it reads the
   private cache and writes the anonymous ``data/`` files the panels use.
2. Copies ``profiles/revision`` to a temporary folder, adds the panels and replaces only the panel
   rows and the caption of the ``fig:framework`` float. Two variants:
   - ``with_e``: rows a|b, c, d and a reservation for e drawn by LaTeX in the working proof only
     (a light frame, no artwork, no curves);
   - ``a_to_d``: the clean option without e.
   The caption is a placeholder as tall as the current one (41 mm); the writer drafts the caption.
3. Compiles with pdfLaTeX and BibTeX; checks no overfull box, Figure 1 on page 3 and the same page
   count as the current article.
4. Writes ``proof/<variant>/main.pdf``, ``proof/<variant>/page3.pdf`` (A4 at print size), an A3
   sheet with the current page 3 beside both variants (``proof/page3_current_vs_proofs.pdf``) and
   PNG renders. The active article is never written.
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
PANELS = ["fig1a_data", "fig1b_coverage", "fig1c_week", "fig1d_methods"]
ROWS = (
    "\\panelrow{\\panel{a}{fig1a_data}\\hfill\\panel{b}{fig1b_coverage}}\n"
    "\\panelrow{\\panel{c}{fig1c_week}}\n"
    "\\panelrow{\\panel{d}{fig1d_methods}}\n"
)
RESERVE_E = (
    "\\panelrow{\\begin{minipage}[t]{168mm}\\vspace{0pt}\\raggedright"
    "{\\sffamily\\bfseries\\fontsize{8}{9.6}\\selectfont\\strut e}\\par\\vspace{0.6pt}"
    "{\\color{black!35}\\setlength{\\fboxrule}{0.4pt}\\setlength{\\fboxsep}{0pt}"
    "\\fbox{\\parbox[c][22mm][c]{167.2mm}{\\centering\\sffamily\\scriptsize"
    " working proof only: space reserved for weather scenarios}}}\\end{minipage}}\n"
)
VARIANTS = {"with_e": ROWS + RESERVE_E, "a_to_d": ROWS}
OLD_ROWS = re.compile(r"(\\panelrow\{\\panel\{[a-e]\}\{meta_framework_[a-e]\}.*\}\n)+")
CAPTION = re.compile(
    r"(\\caption\{\\textbf\{From half-hourly meter readings.*?\}\n\\label\{fig:framework\})", re.S
)
PLACEHOLDER = "\\caption{\\textbf{Caption reserved for the manuscript writer.}\\newline\\rule{0pt}{41mm}}\n\\label{fig:framework}"


def run(cmd, cwd):
    r = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    if r.returncode:
        raise RuntimeError(" ".join(map(str, cmd)) + "\n" + r.stdout[-3000:])
    return r.stdout


def pages(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(pdf).pages)


def compile_tex(work: Path, job: str, bib: bool = True) -> str:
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


def build(variant: str, rows: str) -> Path:
    out = PROOF / variant
    out.mkdir(parents=True, exist_ok=True)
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
        tex, n = OLD_ROWS.subn(rows.replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "panel rows of fig:framework not found"
        tex, n = CAPTION.subn(PLACEHOLDER.replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "caption of fig:framework not found"
        (work / "main.tex").write_text(tex)
        log = compile_tex(work, "main")
        bad = [ln for ln in log.splitlines() if "Overfull" in ln or "missing panel" in ln]
        assert not bad, "\n".join(bad)
        page = int(
            re.search(
                r"\\newlabel\{fig:framework\}\{\{[^}]*\}\{(\d+)\}", (work / "main.aux").read_text()
            ).group(1)
        )
        assert page == 3, f"{variant}: Figure 1 moved to page {page}"
        n_new, n_old = pages(work / "main.pdf"), pages(REVISION / "main.pdf")
        assert n_new == n_old, (variant, n_new, n_old)
        shutil.copyfile(work / "main.pdf", out / "main.pdf")
        (work / "single.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a4paper]{geometry}\n\\usepackage{pdfpages}\n"
            "\\begin{document}\n\\includepdf[pages=3,noautoscale=true]{main.pdf}\n\\end{document}\n"
        )
        compile_tex(work, "single", bib=False)
        shutil.copyfile(work / "single.pdf", out / "page3.pdf")
    run(
        [
            "gs",
            "-q",
            "-dNOPAUSE",
            "-dBATCH",
            "-sDEVICE=png16m",
            "-r150",
            f"-sOutputFile={out / 'page3.png'}",
            str(out / "page3.pdf"),
        ],
        HERE,
    )
    print(f"{variant}: Figure 1 on page {page}; {n_new} pages")
    return out / "page3.pdf"


def main():
    for name in PANELS:
        run([sys.executable, str(HERE / f"{name}.py")], HERE)
    proofs = {v: build(v, rows) for v, rows in VARIANTS.items()}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / "sheet.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a3paper,landscape,margin=0mm]{geometry}\n"
            "\\usepackage{pdfpages}\n\\begin{document}\n"
            f"\\includepdfmerge[nup=2x1,noautoscale=true,delta=0 0]{{{REVISION / 'main.pdf'},3,{proofs['with_e']},1}}\n"
            f"\\includepdfmerge[nup=2x1,noautoscale=true,delta=0 0]{{{REVISION / 'main.pdf'},3,{proofs['a_to_d']},1}}\n"
            "\\end{document}\n"
        )
        compile_tex(work, "sheet", bib=False)
        shutil.copyfile(work / "sheet.pdf", PROOF / "page3_current_vs_proofs.pdf")


if __name__ == "__main__":
    main()
