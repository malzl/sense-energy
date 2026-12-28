"""Set the Figure 2 panels in working copies of the article at print size (two layouts).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/figure2/build_proof.py
    (add --redraw to run the five panel scripts first)

Layouts of the ``fig:data`` float (only its panel rows and caption change; the active article is
never written):

* ``without_e``: a | b, then c (81 mm) | d, the original two-row grid in the new order;
* ``with_e``: a | b, then c across the full width, then d | e.

The caption is replaced by a placeholder as tall as the current one (the writer drafts the new
caption). For each layout the copy is compiled with pdfLaTeX and BibTeX and checked: no missing
panel, no overfull box, Figure 2 still on page 5, same page count as the current article.

Writes to ``proof/``: ``main_<layout>.pdf``, ``page5_<layout>.pdf`` (the page alone, A4, 100 %),
``page5_current_vs_<layout>.pdf`` (current page 5 left, proof right, A3 landscape at 100 %) and PNG
renders of each (150 dpi, plus a greyscale render of each proof page).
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
SCRIPTS = ["fig2a_services", "fig2b_map", "fig2c_profiles", "fig2d_area", "fig2e_capacity"]
LAYOUTS = {
    "without_e": (
        "\\panelrow{\\panel{a}{fig2a_services}\\hfill\\panel{b}{fig2b_map}}\n"
        "\\panelrow{\\panel{c}{fig2c_profiles_half}\\hfill\\panel{d}{fig2d_area}}\n"
    ),
    "with_e": (
        "\\panelrow{\\panel{a}{fig2a_services}\\hfill\\panel{b}{fig2b_map}}\n"
        "\\panelrow{\\panel{c}{fig2c_profiles_full}}\n"
        "\\panelrow{\\panel{d}{fig2d_area}\\hfill\\panel{e}{fig2e_capacity}}\n"
    ),
}
PANELS = [
    "fig2a_services",
    "fig2b_map",
    "fig2c_profiles_half",
    "fig2c_profiles_full",
    "fig2d_area",
    "fig2e_capacity",
]
OLD_ROWS = re.compile(r"\\panelrow\{\\panel\{a\}\{fig1a_map\}.*\n\\panelrow\{\\panel\{c\}\{fig1c_area\}.*\n")
CAPTION = re.compile(
    r"\\caption\{\\textbf\{Clinical services, building size.*?\}\n\\label\{fig:data\}", re.S
)
PLACEHOLDER = (
    "\\caption{\\textbf{Caption reserved for the manuscript writer.}"
    # map credit kept verbatim from the current caption (brief: retain map credits)
    "\\newline\\textbf{b}, Boundaries from the Office for National Statistics. "
    "Contains OS data \\textcopyright{} Crown copyright and database right."
    "\\newline\\rule{0pt}{%s}}\n\\label{fig:data}"
)
CAPTION_HEIGHT = "38mm"  # about the height of the current caption (eight lines at 11 pt)
PAGE = 5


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


def png(pdf: Path, out: Path, grey: bool = False):
    device = "pnggray" if grey else "png16m"
    run(["gs", "-q", "-dNOPAUSE", "-dBATCH", f"-sDEVICE={device}", "-r150", f"-sOutputFile={out}", str(pdf)], HERE)


def build(layout: str, rows: str) -> None:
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
        assert n == 1, "panel rows of fig:data not found"
        tex, n = CAPTION.subn((PLACEHOLDER % CAPTION_HEIGHT).replace("\\", "\\\\"), tex, count=1)
        assert n == 1, "caption of fig:data not found"
        (work / "main.tex").write_text(tex)
        log = compile_tex(work, "main")
        bad = [ln for ln in log.splitlines() if "Overfull" in ln or "missing panel" in ln]
        assert not bad, "\n".join(bad)
        aux = (work / "main.aux").read_text()
        page = int(re.search(r"\\newlabel\{fig:data\}\{\{[^}]*\}\{(\d+)\}", aux).group(1))
        assert page == PAGE, f"Figure 2 moved to page {page}"
        n_new, n_old = pages(work / "main.pdf"), pages(REVISION / "main.pdf")
        assert n_new == n_old, (n_new, n_old)
        shutil.copyfile(work / "main.pdf", PROOF / f"main_{layout}.pdf")

        (work / "sheet.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a3paper,landscape,margin=0mm]{geometry}\n"
            "\\usepackage{pdfpages}\n\\begin{document}\n"
            f"\\includepdfmerge[nup=2x1,noautoscale=true,delta=0 0]"
            f"{{{REVISION / 'main.pdf'},{PAGE},main.pdf,{PAGE}}}\n\\end{{document}}\n"
        )
        compile_tex(work, "sheet", bib=False)
        shutil.copyfile(work / "sheet.pdf", PROOF / f"page5_current_vs_{layout}.pdf")
        (work / "single.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a4paper]{geometry}\n\\usepackage{pdfpages}\n"
            f"\\begin{{document}}\n\\includepdf[pages={PAGE},noautoscale=true]{{main.pdf}}\n"
            "\\end{document}\n"
        )
        compile_tex(work, "single", bib=False)
        shutil.copyfile(work / "single.pdf", PROOF / f"page5_{layout}.pdf")
    png(PROOF / f"page5_{layout}.pdf", PROOF / f"page5_{layout}.png")
    png(PROOF / f"page5_{layout}.pdf", PROOF / f"page5_{layout}_grey.png", grey=True)
    png(PROOF / f"page5_current_vs_{layout}.pdf", PROOF / f"page5_current_vs_{layout}.png")
    print(f"{layout}: Figure 2 on page {page}; {n_new} pages")


def main():
    if "--redraw" in sys.argv:
        for name in SCRIPTS:
            run([sys.executable, "-W", "ignore::DeprecationWarning", str(HERE / f"{name}.py")], HERE)
    PROOF.mkdir(exist_ok=True)
    for layout, rows in LAYOUTS.items():
        build(layout, rows)


if __name__ == "__main__":
    main()
