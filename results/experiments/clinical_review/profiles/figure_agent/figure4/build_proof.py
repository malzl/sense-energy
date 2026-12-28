"""Redraw Figure 4 (first proof) and set it in a working copy of the article at print size.

    nice -n 19 .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/figure4/build_proof.py

1. Runs ``fig4_scores.py`` (scores, published-number checks) and the four panel scripts (``out/``).
2. Copies ``profiles/revision`` to a temporary folder, adds the panels and replaces only the panel
   rows and the caption of the ``fig:benchmark`` float: a full width, then b, c and d in one row.
   The caption is a placeholder as tall as the current one, measured from the current PDF (first
   to last caption baseline). The writer drafts the caption; text and other floats are untouched.
3. Compiles with pdfLaTeX and BibTeX; asserts no overfull box and no missing panel; reports the
   figure's page and the page count against the current article.
4. Writes ``proof/main.pdf``, ``proof/figure4_page.pdf`` (A4, print size), PNG renders in colour
   and greyscale, and ``proof/figure4_current_vs_proof.pdf`` (A3: current page beside the proof).
   The active article is never written.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = HERE.parents[1] / "revision"
PROOF = HERE / "proof"
SCRIPTS = ["fig4_scores", "fig4a_lead", "fig4b_history", "fig4c_sites", "fig4d_reliability"]
PANELS = SCRIPTS[1:]
OLD_ROWS = (
    "\\panelrow{\\panel[0.96]{a}{fig2a_fan}}\n"
    "\\panelrow{\\panel{b}{fig2b_lead}\\hfill\\panel{c}{fig2c_history}}\n"
    "\\panelrow{\\panel{d}{fig2d_sites}\\hfill\\panel{e}{fig2e_reliability}}\n"
)
NEW_ROWS = (
    "\\panelrow{\\panel{a}{fig4a_lead}}\n"
    "\\panelrow{\\panel{b}{fig4b_history}\\hfill\\panel{c}{fig4c_sites}\\hfill\\panel{d}{fig4d_reliability}}\n"
)
CAPTION = re.compile(
    r"\\caption\{\\textbf\{How forecast accuracy varies.*?\}\n\\label\{fig:benchmark\}", re.S
)
CAPTION_START = "How forecast accuracy varies"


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


def caption_geometry(pdf: Path) -> tuple[int, float, int]:
    """Page (1-based) of the current caption, its first-to-last baseline distance (pt), lines."""
    from pypdf import PdfReader

    for number, page in enumerate(PdfReader(pdf).pages, start=1):
        if CAPTION_START not in page.extract_text():
            continue
        lines = []

        def visit(text, cm, tm, *_, lines=lines):
            if text.strip():
                lines.append((tm[5] * cm[3] + cm[5], tm[4] * cm[0] + cm[4], text))

        page.extract_text(visitor_text=visit)
        start = next((y, x) for y, x, t in lines if CAPTION_START in t)
        left = start[1]
        ys = sorted(
            {round(y, 1) for y, x, _ in lines if abs(x - left) < 2.0 and y <= start[0] + 0.1},
            reverse=True,
        )
        chain = [ys[0]]
        for y in ys[1:]:
            if 10.5 <= chain[-1] - y <= 12.0:
                chain.append(y)
            elif chain[-1] - y > 12.0:
                break
        return number, chain[0] - chain[-1], len(chain)
    raise ValueError("current Fig. 4 caption not found")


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


def png(pdf: Path, out: Path, device: str) -> None:
    run(
        [
            "gs",
            "-q",
            "-dNOPAUSE",
            "-dBATCH",
            f"-sDEVICE={device}",
            "-r200",
            f"-sOutputFile={out}",
            str(pdf),
        ],
        HERE,
    )


def main():
    for name in SCRIPTS:
        run([sys.executable, "-W", "error::DeprecationWarning", str(HERE / f"{name}.py")], HERE)
    old_page, height_pt, lines = caption_geometry(REVISION / "main.pdf")
    placeholder = (
        "\\caption{\\textbf{Caption reserved for the manuscript writer.}\\newline"
        f"\\rule{{0pt}}{{{height_pt:.1f}pt}}}}\n\\label{{fig:benchmark}}"
    )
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
        assert tex.count(OLD_ROWS) == 1, "panel rows of fig:benchmark not found"
        tex = tex.replace(OLD_ROWS, NEW_ROWS)
        tex, n = CAPTION.subn(placeholder.replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "caption of fig:benchmark not found"
        (work / "main.tex").write_text(tex)
        log = compile_tex(work, "main")
        bad = [ln for ln in log.splitlines() if "Overfull" in ln or "missing panel" in ln]
        assert not bad, "\n".join(bad)
        aux = (work / "main.aux").read_text()
        page = int(re.search(r"\\newlabel\{fig:benchmark\}\{\{[^}]*\}\{(\d+)\}", aux).group(1))
        n_new, n_old = pages(work / "main.pdf"), pages(REVISION / "main.pdf")
        shutil.copyfile(work / "main.pdf", PROOF / "main.pdf")
        (work / "single.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a4paper]{geometry}\n\\usepackage{pdfpages}\n"
            f"\\begin{{document}}\n\\includepdf[pages={page},noautoscale=true]{{main.pdf}}\n\\end{{document}}\n"
        )
        compile_tex(work, "single", bib=False)
        shutil.copyfile(work / "single.pdf", PROOF / "figure4_page.pdf")
        (work / "sheet.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a3paper,landscape,margin=0mm]{geometry}\n"
            "\\usepackage{pdfpages}\n\\begin{document}\n"
            f"\\includepdfmerge[nup=2x1,noautoscale=true,delta=0 0]{{{REVISION / 'main.pdf'},{old_page},"
            f"{PROOF / 'figure4_page.pdf'},1}}\n\\end{{document}}\n"
        )
        compile_tex(work, "sheet", bib=False)
        shutil.copyfile(work / "sheet.pdf", PROOF / "figure4_current_vs_proof.pdf")
    png(PROOF / "figure4_page.pdf", PROOF / "figure4_page.png", "png16m")
    png(PROOF / "figure4_page.pdf", PROOF / "figure4_page_grey.png", "pnggray")
    print(
        f"caption placeholder {height_pt:.1f} pt ({lines} lines); Figure 4 on page {page} "
        f"(current {old_page}); {n_new} pages (current {n_old})"
    )


if __name__ == "__main__":
    main()
