"""Redraw Figure 6 (first proof) and set it in a working copy of the article at print size.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/figure6/build_proof.py

1. Runs the three panel scripts (``out/``). ``fig6_data.py`` is run separately: it rescores the
   archived forecasts and writes the anonymous ``data/`` files the panels read.
2. Copies ``profiles/revision`` to a temporary folder, replaces only the panel rows of the
   ``fig:covariates`` float (a full width; b | c) and its caption with a placeholder of the
   current caption's height, measured in the article's own preamble. The old temperature panels
   (c, d) are left out: they move to Fig. 7. The figure keeps the article's number (5 here; 6 in
   the proposed sequence).
3. Compiles with pdfLaTeX and BibTeX; checks no overfull box or missing panel and reports the
   figure's page and the page count, against the unchanged article compiled the same way.
4. Writes ``proof/main.pdf``, ``proof/figure6_page.pdf`` (A4 at print size), its PNG in colour and
   in greyscale, and an A3 sheet with the current page beside the proof page
   (``proof/page_current_vs_proof.pdf``). The active article is never written.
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
PANELS = ["fig6a_holidays", "fig6b_weekend", "fig6c_weather"]
ROWS = "\\panelrow{\\panel{a}{fig6a_holidays}}\n\\panelrow{\\panel{b}{fig6b_weekend}\\hfill\\panel{c}{fig6c_weather}}\n"
OLD_ROWS = re.compile(
    r"\\panelrow\{\\panel\{a\}\{fig3a_holiday_dates\}\\hfill\\panel\{b\}\{fig3d_working_week\}\}\n"
    r"\\panelrow\{\\panel\{c\}\{temperature_imports\}\\hfill\\panel\{d\}\{temperature_crps\}\}\n"
)
CAPTION = re.compile(
    r"\\caption\{(\\textbf\{When the bank holiday calendar and local temperature forecasts.*?)\}\n\\label\{fig:covariates\}",
    re.S,
)
PLACEHOLDER = "\\textbf{Caption reserved for the manuscript writer.}"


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


def copy_revision(work: Path):
    for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf"):
        for src in REVISION.glob(pattern):
            dest = work / src.relative_to(REVISION)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)


def figure_page(work: Path) -> int:
    aux = (work / "main.aux").read_text()
    return int(re.search(r"\\newlabel\{fig:covariates\}\{\{[^}]*\}\{(\d+)\}", aux).group(1))


def caption_rule(work: Path, tex: str, caption: str) -> float:
    """Height (pt) to add to the placeholder so it is as tall as the current caption."""
    preamble = tex[: tex.index("\\begin{document}")]
    body = (
        "\\begin{document}\n\\newsavebox\\capA\\newsavebox\\capB\n"
        f"\\sbox\\capA{{\\begin{{minipage}}{{\\textwidth}}\\captionof{{figure}}{{{caption}}}\\end{{minipage}}}}\n"
        f"\\sbox\\capB{{\\begin{{minipage}}{{\\textwidth}}\\captionof{{figure}}{{{PLACEHOLDER}}}\\end{{minipage}}}}\n"
        "\\typeout{CAPA=\\the\\dimexpr\\ht\\capA+\\dp\\capA\\relax}\n"
        "\\typeout{CAPB=\\the\\dimexpr\\ht\\capB+\\dp\\capB\\relax}\n"
        "\\end{document}\n"
    )
    (work / "measure.tex").write_text(preamble + body)
    log = compile_tex(work, "measure", bib=False)
    a = float(re.search(r"CAPA=([\d.]+)pt", log).group(1))
    b = float(re.search(r"CAPB=([\d.]+)pt", log).group(1))
    return a - b


def main():
    for name in PANELS:
        run([sys.executable, str(HERE / f"{name}.py")], HERE)
    PROOF.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder) / "current"
        work.mkdir()
        copy_revision(work)
        compile_tex(work, "main")
        page_old, n_old = figure_page(work), pages(work / "main.pdf")

        work = Path(folder) / "proof"
        work.mkdir()
        copy_revision(work)
        for name in PANELS:
            shutil.copyfile(HERE / "out" / f"{name}.pdf", work / "figures" / f"{name}.pdf")
        tex = (work / "main.tex").read_text()
        caption = CAPTION.search(tex).group(1)
        extra = caption_rule(work, tex, caption)
        tex, n = OLD_ROWS.subn(ROWS.replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "panel rows of fig:covariates not found"
        new = f"\\caption{{{PLACEHOLDER}\\newline\\rule{{0pt}}{{{extra:.1f}pt}}}}\n\\label{{fig:covariates}}"
        tex, n = CAPTION.subn(new.replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "caption of fig:covariates not found"
        (work / "main.tex").write_text(tex)
        log = compile_tex(work, "main")
        bad = [ln for ln in log.splitlines() if "Overfull" in ln or "missing panel" in ln]
        assert not bad, "\n".join(bad)
        page_new, n_new = figure_page(work), pages(work / "main.pdf")
        shutil.copyfile(work / "main.pdf", PROOF / "main.pdf")
        (work / "single.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a4paper]{geometry}\n\\usepackage{pdfpages}\n"
            f"\\begin{{document}}\n\\includepdf[pages={page_new},noautoscale=true]{{main.pdf}}\n\\end{{document}}\n"
        )
        compile_tex(work, "single", bib=False)
        shutil.copyfile(work / "single.pdf", PROOF / "figure6_page.pdf")
        (work / "sheet.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a3paper,landscape,margin=0mm]{geometry}\n"
            "\\usepackage{pdfpages}\n\\begin{document}\n"
            f"\\includepdfmerge[nup=2x1,noautoscale=true,delta=0 0]{{{REVISION / 'main.pdf'},{page_old},{PROOF / 'figure6_page.pdf'},1}}\n"
            "\\end{document}\n"
        )
        compile_tex(work, "sheet", bib=False)
        shutil.copyfile(work / "sheet.pdf", PROOF / "page_current_vs_proof.pdf")
    for device, suffix in (("png16m", ""), ("pnggray", "_grey")):
        run(["gs", "-q", "-dNOPAUSE", "-dBATCH", f"-sDEVICE={device}", "-r150",
             f"-sOutputFile={PROOF / f'figure6_page{suffix}.png'}", str(PROOF / "figure6_page.pdf")], HERE)  # fmt: skip
    print(f"caption placeholder: +{extra:.1f} pt")
    print(
        f"current article: figure on page {page_old}, {n_old} pages (revision/main.pdf: {pages(REVISION / 'main.pdf')})"
    )
    print(f"proof: figure on page {page_new}, {n_new} pages")


if __name__ == "__main__":
    main()
