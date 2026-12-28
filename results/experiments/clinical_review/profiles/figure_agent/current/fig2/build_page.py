"""Page check of the new Figure 2 in a scratch copy of the integrated article.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/fig2/build_page.py [--render]

1. ``--render`` first runs the panel scripts (a-d and the key).
2. Copies ``../../integrated`` (never written) to a temporary folder, applies ``proof_edit.edit_fig2``
   and replaces the ``fig:data`` caption by a placeholder as tall as the current caption text (the
   macro of ``../build_proof.py``, copied here so that this check stands alone).
3. Measures the free height for e: one pdfLaTeX pass with a 240 mm reservation gives "Float too
   large for page by X"; the room is 240 mm - X. Fails unless ``E_HEIGHT_MM`` is 0.5-2.5 mm below it.
4. Compiles with ``E_HEIGHT_MM`` (pdfLaTeX, BibTeX, pdfLaTeX x3) and fails on an overfull box, an
   oversized float, an undefined or duplicated label or a missing panel. Also compiles the untouched
   copy for the page count and the page of Figure 2.
5. Writes ``proof/figure2_page.pdf``, ``_grey.pdf`` (Ghostscript grey conversion), PNG renders at
   150 dpi and ``proof/page_check.json``.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from proof_edit import E_HEIGHT_MM, PANELS, edit_fig2

HERE = Path(__file__).resolve().parent
INTEGRATED = HERE.parents[1] / "integrated"
PROOF = HERE / "proof"
SCRIPTS = ["fig2a_profiles", "fig2b_services", "fig2c_area", "fig2d_capacity", "fig2_key"]
PT_PER_MM = 72.27 / 25.4
PROBE_MM = 240.0
RESERVE = r"""
% Proof copy only: caption placeholder as tall as the caption text it replaces.
\newlength{\capreserve}
\newsavebox{\capbox}
\newcommand{\ReserveCaption}[1]{%
  \sbox{\capbox}{\parbox{\linewidth}{\footnotesize\raggedright #1}}%
  \setlength{\capreserve}{\dimexpr\ht\capbox+\dp\capbox-\baselineskip\relax}%
  \caption{\textbf{Caption reserved for the manuscript writer.}\newline\rule{0pt}{\capreserve}}}
"""
BAD = ("Overfull", "Float too large", "undefined", "multiply defined", "missing panel")


def run(cmd, cwd):
    r = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    if r.returncode:
        raise RuntimeError(" ".join(map(str, cmd)) + "\n" + r.stdout[-3000:])
    return r.stdout


def latex(work: Path, passes: int = 3, bib: bool = True) -> str:
    cmd = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    run(cmd, work)
    if bib:
        run(["bibtex", "main"], work)
    for _ in range(passes - 1 + bib):
        run(cmd, work)
    return (work / "main.log").read_text(errors="replace")


def caption_span(body):
    start = body.index("\\caption{")
    depth, i = 0, start + len("\\caption")
    while True:
        c = body[i]
        if c == "\\":
            i += 2
            continue
        depth += c == "{"
        depth -= c == "}"
        i += 1
        if depth == 0:
            return start, i


def proof_tex(tex: str, e_mm: float) -> str:
    tex = tex.replace("\\begin{document}", RESERVE + "\n\\begin{document}", 1)
    tex = edit_fig2(tex, e_mm)
    at = tex.index("\\label{fig:data}")
    start = tex.rindex("\\begin{figure}", 0, at)
    end = tex.index("\\end{figure}", at)
    body = tex[start:end]
    a, b = caption_span(body)
    body = body[:a] + "\\ReserveCaption" + body[a + len("\\caption") : b] + body[b:]
    return tex[:start] + body + tex[end:]


def copy_article(work: Path, panels: bool) -> None:
    for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf"):
        for src in INTEGRATED.glob(pattern):
            dest = work / src.relative_to(INTEGRATED)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    if panels:
        for name in PANELS:
            shutil.copyfile(HERE / "out" / f"{name}.pdf", work / "figures" / f"{name}.pdf")


def page_of(work: Path, label: str) -> int:
    aux = (work / "main.aux").read_text()
    return int(
        re.search(r"\\newlabel\{" + re.escape(label) + r"\}\{\{\d+\}\{(\d+)\}", aux).group(1)
    )


def pages(pdf: Path) -> int:
    from pypdf import PdfReader

    return len(PdfReader(pdf).pages)


def main():
    if "--render" in sys.argv:
        for name in SCRIPTS:
            run([sys.executable, str(HERE / f"{name}.py")], HERE)
    missing = [n for n in PANELS if not (HERE / "out" / f"{n}.pdf").exists()]
    assert not missing, missing
    PROOF.mkdir(exist_ok=True)
    source = (INTEGRATED / "main.tex").read_text()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        # Untouched copy: page count and page of Figure 2.
        copy_article(work, panels=False)
        latex(work)
        base_pages, base_page = pages(work / "main.pdf"), page_of(work, "fig:data")

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        copy_article(work, panels=True)
        (work / "main.tex").write_text(proof_tex(source, PROBE_MM))
        log = latex(work, passes=1, bib=False)
        over = re.findall(r"Float too large for page by ([\d.]+)pt", log)
        assert len(over) == 1, over
        room_mm = PROBE_MM - float(over[0]) / PT_PER_MM
        slack = room_mm - E_HEIGHT_MM
        assert 0.5 <= slack <= 2.5, (
            f"set E_HEIGHT_MM to about {room_mm - 1:.1f} (room {room_mm:.2f} mm)"
        )

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        copy_article(work, panels=True)
        (work / "main.tex").write_text(proof_tex(source, E_HEIGHT_MM))
        log = latex(work)
        bad = [ln for ln in log.splitlines() if any(k in ln for k in BAD)]
        assert not bad, "\n".join(bad)
        page, n_pages = page_of(work, "fig:data"), pages(work / "main.pdf")
        from pypdf import PdfReader, PdfWriter

        writer = PdfWriter()
        writer.add_page(PdfReader(work / "main.pdf").pages[page - 1])
        out = PROOF / "figure2_page.pdf"
        with out.open("wb") as fh:
            writer.write(fh)
        shutil.copyfile(work / "main.tex", PROOF / "main_fig2.tex")
    grey = PROOF / "figure2_page_grey.pdf"
    run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-sColorConversionStrategy=Gray",
         "-dProcessColorModel=/DeviceGray", f"-sOutputFile={grey}", str(out)], PROOF)  # fmt: skip
    for src, dev in ((out, "png16m"), (grey, "pnggray")):
        run(["gs", "-q", "-dNOPAUSE", "-dBATCH", f"-sDEVICE={dev}", "-r150",
             f"-sOutputFile={src.with_suffix('.png')}", str(src)], PROOF)  # fmt: skip
    check = dict(
        figure2_page=page,
        figure2_page_untouched=base_page,
        pages=n_pages,
        pages_untouched=base_pages,
        e_height_mm=E_HEIGHT_MM,
        e_room_mm=round(room_mm, 2),
        e_slack_mm=round(slack, 2),
        panels=PANELS,
    )
    (PROOF / "page_check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
