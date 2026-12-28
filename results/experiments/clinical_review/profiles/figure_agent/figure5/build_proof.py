"""Draw Figure 5 (first proof) and set it in a working copy of the article at print size.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/figure5/build_proof.py

1. Runs the three panel scripts (``out/``).
2. Copies ``profiles/revision`` to a temporary folder, adds the panels and inserts one new float
   directly after the ``fig:benchmark`` float: rows a|b and c, a placeholder caption about as tall as
   the writer's caption is likely to be (40 mm), label ``fig:sitedays``. Nothing else changes; the
   active article is never written.
3. Compiles with pdfLaTeX and BibTeX; checks there are no overfull boxes or missing panels; records
   the page of the new figure and the page count against the current article.
4. Writes ``proof/main.pdf``, ``proof/figure5_page.pdf`` (A4 page at print size) and PNG renders of
   that page in colour and greyscale.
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
PANELS = ["fig5a_area", "fig5b_width", "fig5c_weekday"]
FLOAT = (
    "\\begin{figure}[p]\n"
    "\\panelrow{\\panel{a}{fig5a_area}\\hfill\\panel{b}{fig5b_width}}\n"
    "\\panelrow{\\panel{c}{fig5c_weekday}}\n"
    "\\caption{\\textbf{Caption reserved for the manuscript writer.}\\newline\\rule{0pt}{40mm}}\n"
    "\\label{fig:sitedays}\n"
    "\\end{figure}\n"
)
AFTER = re.compile(r"(\\label\{fig:benchmark\}\n\\end\{figure\}\n)")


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


def main():
    for name in PANELS:
        run([sys.executable, str(HERE / f"{name}.py")], HERE)
    PROOF.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf"):
            for src in REVISION.glob(pattern):
                dest = work / src.relative_to(REVISION)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for name in PANELS:
            dest = work / "figures" / f"{name}.pdf"
            assert not dest.exists(), f"{name} would replace an article panel"
            shutil.copyfile(HERE / "out" / f"{name}.pdf", dest)
        tex = (work / "main.tex").read_text()
        tex, n = AFTER.subn(lambda m: m.group(1) + FLOAT, tex, count=1)
        assert n == 1, "end of the fig:benchmark float not found"
        (work / "main.tex").write_text(tex)
        log = compile_tex(work, "main")
        bad = [ln for ln in log.splitlines() if "Overfull" in ln or "missing panel" in ln]
        assert not bad, "\n".join(bad)
        aux = (work / "main.aux").read_text()
        page = int(re.search(r"\\newlabel\{fig:sitedays\}\{\{([^}]*)\}\{(\d+)\}", aux).group(2))
        number = re.search(r"\\newlabel\{fig:sitedays\}\{\{([^}]*)\}", aux).group(1)
        n_new, n_old = pages(work / "main.pdf"), pages(REVISION / "main.pdf")
        shutil.copyfile(work / "main.pdf", PROOF / "main.pdf")
        (work / "single.tex").write_text(
            "\\documentclass{article}\n\\usepackage[a4paper]{geometry}\n\\usepackage{pdfpages}\n"
            f"\\begin{{document}}\n\\includepdf[pages={page},noautoscale=true]{{main.pdf}}\n\\end{{document}}\n"
        )
        compile_tex(work, "single", bib=False)
        shutil.copyfile(work / "single.pdf", PROOF / "figure5_page.pdf")
    for device, suffix in (("png16m", ""), ("pnggray", "_grey")):
        run(["gs", "-q", "-dNOPAUSE", "-dBATCH", f"-sDEVICE={device}", "-r200",
             f"-sOutputFile={PROOF / f'figure5_page{suffix}.png'}", str(PROOF / "figure5_page.pdf")], HERE)  # fmt: skip
    print(f"new figure numbered {number} on page {page}; {n_new} pages (current article {n_old})")


if __name__ == "__main__":
    main()
