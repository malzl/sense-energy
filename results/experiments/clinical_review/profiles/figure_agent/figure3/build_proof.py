"""Redraw the Figure 3 panels and set them in a working copy of the article at print size.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/figure3/build_proof.py

1. Runs the three panel scripts (``out/``).
2. Copies ``profiles/revision`` (tex, bib, bst, figure PDFs) to a temporary folder and inserts the
   new figure as a separate float (label ``fig:sources``) directly before the current Figure 3
   float (``fig:season``), so that it is numbered 3 and every later figure moves up by one. No
   existing float, panel or caption is changed; the original Fig. 6 stays for comparison. The new
   caption is a placeholder 40 mm tall (the manuscript writer drafts it). The active article is
   never written.
3. Compiles with pdfLaTeX and BibTeX (the unchanged article too, to find its weather page) and
   checks: no missing panel, no overfull box, page count = original + 1.
4. Writes ``proof/main.pdf`` (working copy), ``proof/figure3_page.pdf`` (the new page, A4 at print
   size), ``proof/weather_page_original_vs_figure3.pdf`` (original Fig. 6 page left, new page
   right, A3 landscape at 100 %) and PNG renders (colour and greyscale).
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
PANELS = ["fig3a_map", "fig3b_traces", "fig3c_visits"]
FLOAT = (
    "\\begin{figure}[p]\n"
    "\\panelrow{\\panel{a}{fig3a_map}\\hfill\\panel{b}{fig3b_traces}}\n"
    "\\panelrow{\\panel{c}{fig3c_visits}}\n"
    "\\caption{\\textbf{Caption reserved for the manuscript writer.}\\newline\\rule{0pt}{40mm}}\n"
    "\\label{fig:sources}\n"
    "\\end{figure}\n"
)
SEASON = re.compile(r"\\begin\{figure\}\[p\]\n(?=(?:(?!\\end\{figure\}).)*?\\label\{fig:season\})", re.S)


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode:
        raise RuntimeError(" ".join(map(str, cmd)) + "\n" + r.stdout[-3000:])
    return r.stdout


def pages(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(pdf).pages)


def compile_tex(work: Path, job: str, bib: bool = True) -> str:
    latex = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", job + ".tex"]
    run(latex, work)
    if bib:
        run(["bibtex", job], work)
    for _ in range(2):
        run(latex, work)
    return (work / f"{job}.log").read_text(errors="replace")


def label_page(aux: Path, label: str) -> int:
    return int(re.search(r"\\newlabel\{%s\}\{\{[^}]*\}\{(\d+)\}" % re.escape(label), aux.read_text()).group(1))


def copy_revision(dest: Path):
    for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf"):
        for src in REVISION.glob(pattern):
            out = dest / src.relative_to(REVISION)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)


def main():
    for name in PANELS:
        run([sys.executable, str(HERE / f"{name}.py")], HERE)
    PROOF.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        base, work = Path(folder) / "original", Path(folder) / "proof"
        copy_revision(base)
        copy_revision(work)
        compile_tex(base, "main")
        weather_page = label_page(base / "main.aux", "fig:weather")

        for name in PANELS:
            shutil.copyfile(HERE / "out" / f"{name}.pdf", work / "figures" / f"{name}.pdf")
        tex = (work / "main.tex").read_text()
        tex, n = SEASON.subn(lambda m: FLOAT + m.group(0), tex, count=1)
        assert n == 1, "float of fig:season not found"
        (work / "main.tex").write_text(tex)
        log = compile_tex(work, "main")
        bad = [ln for ln in log.splitlines() if "Overfull" in ln or "missing panel" in ln]
        assert not bad, "\n".join(bad)
        page = label_page(work / "main.aux", "fig:sources")
        number = re.search(r"\\newlabel\{fig:sources\}\{\{([^}]*)\}", (work / "main.aux").read_text()).group(1)
        n_new, n_old = pages(work / "main.pdf"), pages(REVISION / "main.pdf")
        assert n_new == n_old + 1, (n_new, n_old)
        shutil.copyfile(work / "main.pdf", PROOF / "main.pdf")

        (work / "sheet.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a3paper,landscape,margin=0mm]{geometry}\n"
            "\\usepackage{pdfpages}\n\\begin{document}\n"
            f"\\includepdfmerge[nup=2x1,noautoscale=true,delta=0 0]{{{REVISION / 'main.pdf'},{weather_page},main.pdf,{page}}}\n"
            "\\end{document}\n"
        )
        compile_tex(work, "sheet", bib=False)
        shutil.copyfile(work / "sheet.pdf", PROOF / "weather_page_original_vs_figure3.pdf")
        (work / "single.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a4paper]{geometry}\n\\usepackage{pdfpages}\n"
            f"\\begin{{document}}\n\\includepdf[pages={page},noautoscale=true]{{main.pdf}}\n\\end{{document}}\n"
        )
        compile_tex(work, "single", bib=False)
        shutil.copyfile(work / "single.pdf", PROOF / "figure3_page.pdf")
    for name in ("figure3_page", "weather_page_original_vs_figure3"):
        run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r150",
             f"-sOutputFile={PROOF / (name + '.png')}", str(PROOF / f'{name}.pdf')], HERE)
    run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pnggray", "-r150",
         f"-sOutputFile={PROOF / 'figure3_page_grey.png'}", str(PROOF / "figure3_page.pdf")], HERE)
    print(f"Figure {number} on page {page} (original Fig. 6 on page {weather_page}); {n_new} pages "
          f"(was {n_old}); proof in {PROOF}")


if __name__ == "__main__":
    main()
