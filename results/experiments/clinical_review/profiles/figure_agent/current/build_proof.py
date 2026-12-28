"""Combined in-context proof of Figures 1-5 for the brief of 22 December 2026 (``README.md``).

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/build_proof.py [--cadence 24h] [--no-render]

1. Renders the panels: ``fig1/`` (one forecast issue; no cadence) and ``fig4/``, ``fig5/`` with
   ``--cadence`` (24h = daily issue at 16:30, the layout proof; 6h once the tables exist).
2. Copies the integrated article (``../integrated``, never written) to a temporary folder and
   changes only the copy:
   - Fig. 1: a-c replaced by ``fig1/out`` (same names); the old d replaced by d (inputs) and e
     (models), both full width; the page has no page style (``floatpag``) and the
     float reaches 10 mm into the top and 14 mm into the bottom margin (request of 22 December);
   - Fig. 2: the new layout of ``fig2/`` (a profiles; b-d by site type, area and capacity; key;
     e reserved), rows set by ``fig2/proof_edit.py``;
   - Fig. 3 keeps the integrated map (a); b has blue ensemble bands and c a legend for the shading
     (``fig3/``, drawn by the unchanged scripts of ``../figure3``);
   - the artwork of ``fig:benchmark`` replaced by Fig. 4; Fig. 5 inserted directly after it as a
     new float (``fig:errors``);
   - the captions of Figs 1-5 are the suggestions in ``captions/fig<N>.tex``;
   - display numbers in the copy's preamble: Fig. 5 added, the covariate and trust figures moved
     to 6 and 7 (the live draft is not renumbered).
3. Compiles (pdfLaTeX, BibTeX, pdfLaTeX x3); fails on an overfull box, an undefined reference, a
   missing panel or a figure taller than its page; records the page of each figure and the page count.
4. Writes ``proof/<stem>.pdf`` (the article in context), ``proof/figure<N>_page.pdf`` and
   ``_grey.pdf`` at print size, PNG renders, and ``proof/build_check.json``. The stem carries the
   production note ("Daily issue at 16:30 · layout proof"), which stays out of the artwork.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fig2"))
from proof_edit import E_HEIGHT_MM, edit_fig2  # noqa: E402
from proof_edit import PANELS as FIG2  # noqa: E402

INTEGRATED = HERE.parent / "integrated"
PROOF = HERE / "proof"
STEM = {
    "24h": "daily_issue_1630_layout_proof",
    "6h": "six_hourly_issue_proof",
    "12h": "twelve_hourly_issue_proof",
}
NOTE = {"24h": "Daily issue at 16:30 · layout proof"}
FIG1 = ["fig1a_data", "fig1b_coverage", "fig1c_week", "fig1d_inputs", "fig1e_methods"]
FIG1_OLD_D = "\\panelrow{\\panel{d}{fig1d_methods}}\n"
FULL_PAGE = dict(top=10, bottom=14)  # mm taken from the margins of the Fig. 1 page (no page style)
FIG3 = {"fig3b_traces": "fig3b", "fig3c_visits": "fig3c"}  # panel: script; a stays integrated
FIG4 = ["fig4a_crps", "fig4b_mae", "fig4c_coverage", "fig4d_reliability"]
FIG5 = ["fig5a_kw", "fig5b_pct", "fig5c_weekday", "fig5d_lowest"]
LABELS = ["fig:framework", "fig:data", "fig:sources", "fig:benchmark", "fig:errors"]
PREAMBLE = r"""
% Proof copy only: report the height left on the page of the full-page Fig. 1.
\usepackage{floatpag}
\makeatletter
\newcommand{\ReportSpare}{\let\proof@endbox\@endfloatbox
  \def\@endfloatbox{\proof@endbox
    \typeout{FIG1SPARE \the\dimexpr\textheight-\ht\@currbox-\dp\@currbox\relax}}}
\makeatother
"""
# Data credits that each caption must contain, verbatim from the integrated captions. The
# map credit moves with the map from Fig. 2 to Fig. 1a; Fig. 1d shows ECMWF open data and visits.
MAP_CREDIT = [
    "Boundaries from the Office for National Statistics.",
    "Contains OS data \\textcopyright{} Crown copyright and database right.",
]
ECMWF = "Contains ECMWF open data (CC BY 4.0)."
OXFORD = "The Oxford Partnership supplied the mobile phone estimates."
# Suggested captions, one file per figure (request of 22 December: captions come with the figures).
CAPTIONS = {label: HERE / f"captions/fig{k}.tex" for k, label in enumerate(LABELS, start=1)}
CREDITS = {
    "fig:framework": MAP_CREDIT + [ECMWF, OXFORD],
    "fig:sources": [
        "Map data from the TIGGE archive, boundaries from Natural Earth.",
        ECMWF,
        OXFORD,
    ],
}
FIG5_FLOAT = (
    "\n\\begin{figure}[p]\n"
    "\\panelrow{\\panel{a}{fig5a_kw}\\hfill\\panel{b}{fig5b_pct}}\n"
    "\\panelrow{\\panel{c}{fig5c_weekday}}\n"
    "%D%"
    "\\caption{}\n"
    "\\label{fig:errors}\n\\end{figure}\n"
)


def run(cmd, cwd):
    r = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    )
    if r.returncode:
        raise RuntimeError(" ".join(map(str, cmd)) + "\n" + r.stdout[-3000:])
    return r.stdout


def render(cadence):
    for name in FIG1:
        run([sys.executable, str(HERE / "fig1" / f"{name}.py")], HERE / "fig1")
    for script in sorted((HERE / "fig2").glob("fig2*.py")):
        run([sys.executable, str(script)], HERE / "fig2")
    for script in FIG3.values():
        run([sys.executable, str(HERE / "fig3" / f"{script}.py")], HERE / "fig3")
    for folder in ("fig4", "fig5"):
        for script in sorted((HERE / folder).glob(f"{folder}*.py")):
            run([sys.executable, str(script), "--cadence", cadence], HERE / folder)


def float_span(tex, label):
    """Start and end offsets of the figure environment holding \\label{label}."""
    at = tex.index(f"\\label{{{label}}}")
    start = tex.rindex("\\begin{figure}", 0, at)
    end = tex.index("\\end{figure}", at) + len("\\end{figure}")
    return start, end


def caption_span(body):
    """Offsets of \\caption{...} (balanced braces) within a float body."""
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


def set_caption(tex, label):
    start, end = float_span(tex, label)
    body = tex[start:end]
    a, b = caption_span(body)
    text = CAPTIONS[label].read_text().strip()
    assert all(x in text for x in CREDITS.get(label, [])), f"{label}: data credit missing"
    return tex[:start] + body[:a] + "\\caption{" + text + "}" + body[b:] + tex[end:]


def edit(tex, with_5d, fig2e_mm=E_HEIGHT_MM):
    for sentence in {x for v in CREDITS.values() for x in v}:
        assert sentence in tex, sentence  # credits are copied verbatim from the integrated captions
    tex = tex.replace("\\begin{document}", PREAMBLE + "\n\\begin{document}", 1)
    for old, new in (
        ("{fig:covariates}{5}", "{fig:covariates}{6}"),
        ("{fig:trusts}{6}", "{fig:trusts}{7}"),
    ):
        assert tex.count("\\DisplayNumber" + old) == 1, old
        tex = tex.replace("\\DisplayNumber" + old, "\\DisplayNumber" + new)
    tex = tex.replace(
        "\\DisplayNumber{fig:benchmark}{4}",
        "\\DisplayNumber{fig:benchmark}{4}\n\\DisplayNumber{fig:errors}{5}",
        1,
    )
    # Fig. 1: rows a|b and c as in the integrated article; d (inputs) and e (methods) replace the
    # old d at full width; the page is set without page style and uses part of the margins.
    s, e = float_span(tex, "fig:framework")
    body = tex[s:e]
    assert body.count(FIG1_OLD_D) == 1 and body.startswith("\\begin{figure}[p]\n")
    body = body.replace(
        FIG1_OLD_D,
        "\\panelrow{\\panel{d}{fig1d_inputs}}\n\\panelrow{\\panel{e}{fig1e_methods}}\n",
    )
    body = body.replace(
        "\\begin{figure}[p]\n",
        f"\\begin{{figure}}[p]\n\\ReportSpare\\thisfloatpagestyle{{empty}}\\vspace*{{-{FULL_PAGE['top']}mm}}\n",
        1,
    )
    body = body.replace("\\end{figure}", f"\\vspace{{-{FULL_PAGE['bottom']}mm}}\n\\end{{figure}}")
    tex = tex[:s] + body + tex[e:]
    s, e = float_span(tex, "fig:framework")
    assert re.findall(r"\\panel(?:\[[^]]*\])?\{(\w)\}\{(\w+)\}", tex[s:e]) == list(
        zip("abcde", FIG1, strict=True)
    )
    # Fig. 2: new layout from the Fig. 2 fork (current/fig2/proof_edit.py).
    tex = edit_fig2(tex, fig2e_mm)
    # Fig. 4: replace the benchmark rows.
    s, e = float_span(tex, "fig:benchmark")
    body = tex[s:e]
    rows = re.compile(r"(\\panelrow\{.*\}\n)+")
    new_rows = (
        "\\panelrow{\\panel{a}{fig4a_crps}}\n"
        "\\panelrow{\\panel{b}{fig4b_mae}\\hfill\\panel{c}{fig4c_coverage}\\hfill\\panel{d}{fig4d_reliability}}\n"
    )
    body, n = rows.subn(new_rows.replace("\\", "\\\\"), body, count=1)
    assert n == 1
    tex = tex[:s] + body + tex[e:]
    s, e = float_span(tex, "fig:benchmark")
    fig5 = FIG5_FLOAT.replace("%D%", "\\panelrow{\\panel{d}{fig5d_lowest}}\n" if with_5d else "")
    tex = tex[:e] + fig5 + tex[e:]
    for label in LABELS:
        tex = set_caption(tex, label)
    return tex


def compile_tex(work, draft=False):
    latex = [
        "pdflatex",
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "main.tex",
    ]
    run(latex, work)
    bib = run(["bibtex", "main"], work)
    for _ in range(3):
        run(latex, work)
    log = (work / "main.log").read_text(errors="replace")
    keys = ("Overfull", "undefined", "multiply defined") + (() if draft else ("missing panel",))
    bad = [ln for ln in log.splitlines() if any(k in ln for k in keys)]
    assert not bad and "Warning--" not in bib, "\n".join(bad) + bib
    warnings = [ln for ln in log.splitlines() if "Warning" in ln]
    return warnings


PT_MM = 25.4 / 72.27


def fig1_spare_mm(work):
    """Free height left on the Fig. 1 page below its caption, measured in the log."""
    found = re.findall(r"FIG1SPARE ([-\d.]+)pt", (work / "main.log").read_text(errors="replace"))
    return round(float(found[-1]) * PT_MM, 1)


def overflow(work, label):
    """Points by which the float holding ``label`` exceeds its page (0 if it fits)."""
    tex = (work / "main.tex").read_text()
    s, e = float_span(tex, label)
    lines = range(tex[:s].count("\n") + 1, tex[:e].count("\n") + 2)
    log = (work / "main.log").read_text(errors="replace")
    over = [float(x) for x, line in re.findall(r"Float too large for page by ([\d.]+)pt on input line (\d+)", log)
            if int(line) in lines]  # fmt: skip
    return max(over, default=0.0)


def pages_of(work):
    aux = (work / "main.aux").read_text()
    out = {}
    for label in LABELS:
        m = re.search(r"\\newlabel\{" + re.escape(label) + r"\}\{\{(\d+)\}\{(\d+)\}", aux)
        out[label] = dict(number=int(m.group(1)), page=int(m.group(2)))
    return out


def page_files(pdf, figures, stem):
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(pdf)
    for k, (label, info) in enumerate(figures.items(), start=1):
        writer = PdfWriter()
        writer.add_page(reader.pages[info["page"] - 1])
        page = PROOF / f"figure{k}_page.pdf"
        with page.open("wb") as fh:
            writer.write(fh)
        grey = PROOF / f"figure{k}_page_grey.pdf"
        run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-sColorConversionStrategy=Gray",
             "-dProcessColorModel=/DeviceGray", f"-sOutputFile={grey}", str(page)], PROOF)  # fmt: skip
        for src, dev in ((page, "png16m"), (grey, "pnggray")):
            run(["gs", "-q", "-dNOPAUSE", "-dBATCH", f"-sDEVICE={dev}", "-r150",
                 f"-sOutputFile={src.with_suffix('.png')}", str(src)], PROOF)  # fmt: skip
        assert label == LABELS[k - 1]
    return len(reader.pages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadence", default="24h", choices=sorted(STEM))
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument(
        "--without-5d", action="store_true", help="move Fig. 5d to a supplementary proof"
    )
    ap.add_argument(
        "--draft",
        action="store_true",
        help="allow missing panels (layout test only; writes to /tmp scratch)",
    )
    args = ap.parse_args()
    if not args.no_render:
        render(args.cadence)
    panels = [HERE / "fig1/out" / f"{n}.pdf" for n in FIG1]
    panels += [HERE / "fig2/out" / f"{n}.pdf" for n in FIG2]
    panels += [HERE / "fig3/out" / f"{n}.pdf" for n in FIG3]
    panels += [HERE / "fig4/out" / f"{n}.pdf" for n in FIG4]
    panels += [
        HERE / "fig5/out" / f"{n}.pdf" for n in FIG5 if n != "fig5d_lowest" or not args.without_5d
    ]
    missing = [p.name for p in panels if not p.exists()]
    assert args.draft or not missing, missing
    panels = [p for p in panels if p.exists()]
    global PROOF
    if args.draft:
        PROOF = Path(tempfile.mkdtemp(prefix="fig_proof_draft_"))
    PROOF.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for pattern in ("*.tex", "*.bib", "*.bst", "figures/*.pdf"):
            for src in INTEGRATED.glob(pattern):
                dest = work / src.relative_to(INTEGRATED)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for p in panels:
            shutil.copyfile(p, work / "figures" / p.name)
        source = (work / "main.tex").read_text()
        (work / "main.tex").write_text(edit(source, not args.without_5d))
        warnings = compile_tex(work, args.draft)
        spare = fig1_spare_mm(work)
        over2, e_mm = overflow(work, "fig:data"), E_HEIGHT_MM
        if over2:  # the reserved row e of Fig. 2 takes what remains of its page (0.5 mm steps)
            e_mm = E_HEIGHT_MM - math.ceil((over2 * PT_MM + 0.2) * 2) / 2
            (work / "main.tex").write_text(edit(source, not args.without_5d, e_mm))
            warnings = compile_tex(work, args.draft)
        tall = {x: overflow(work, x) for x in LABELS if overflow(work, x)}
        assert not tall, f"figure and caption exceed the page (pt): {tall}"
        figures = pages_of(work)
        assert [v["number"] for v in figures.values()] == [1, 2, 3, 4, 5], figures
        out = PROOF / f"{STEM[args.cadence]}.pdf"
        shutil.copyfile(work / "main.pdf", out)
        shutil.copyfile(work / "main.tex", PROOF / f"{STEM[args.cadence]}.tex")
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(out))
    writer.add_metadata({"/Title": NOTE.get(args.cadence, STEM[args.cadence])})
    with out.open("wb") as fh:
        writer.write(fh)
    n_pages = page_files(out, figures, STEM[args.cadence])
    check = dict(cadence=args.cadence, note=NOTE.get(args.cadence), pages=n_pages,
                 integrated_pages=len(PdfReader(INTEGRATED / "main.pdf").pages), figures=figures,
                 latex_warnings=warnings, fig5d=not args.without_5d,
                 fig2e_reserved_mm=e_mm,
                 fig1_spare_mm=spare)  # fmt: skip
    (PROOF / "build_check.json").write_text(json.dumps(check, indent=2))
    print(json.dumps({k: v for k, v in check.items() if k != "latex_warnings"}, indent=1))
    print(f"{len(warnings)} LaTeX warnings (see build_check.json)")


if __name__ == "__main__":
    main()
