"""Standalone page proofs of the geography figure and the national figure, in the article's style.

Uses the live preamble (read only) in a temporary folder; writes proof/<name>.pdf and _grey.pdf.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[2] / "revision"
PAGES = {
    "geography": (
        HERE / "out",
        "fig_geography",
        [
            ["a:geography_sites", "b:geography_seasons"],
            ["c:geography_curves"],
            ["d:geography_adjusted", "e:geography_distance"],
        ],
    ),
    "national": (
        HERE.parent / "fig5_weather/out",
        "fig_national",
        [["a:spatial_map_before", "b:spatial_map_after", "c:spatial_regions"], [":spatial_key"]],
    ),
}

(HERE / "proof").mkdir(exist_ok=True)
tex = (LIVE / "main.tex").read_text()
head = tex[: tex.index("\\begin{document}")]
for name, (folder, caption, rows) in PAGES.items():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for f in LIVE.iterdir():
            if f.suffix in {".cls", ".sty", ".bst", ".bib"}:
                shutil.copy(f, work)
        body = []
        for row in rows:
            cells = []
            for item in row:
                letter, file = item.split(":")
                shutil.copy(folder / f"{file}.pdf", work)
                cells.append(
                    f"\\panel{{{letter}}}{{{file}}}"
                    if letter
                    else f"\\includegraphics{{{file}.pdf}}"
                )
            body.append("\\panelrow{" + "\\hfill".join(cells) + "}")
        text = "\n".join(["\\graphicspath{{./}{./figures/}}\\begin{document}\\thispagestyle{empty}", "\\begin{figure}[p]", *body,
                          (HERE.parent / f"captions/{caption}.tex").read_text(), "\\end{figure}", "\\end{document}"])  # fmt: skip
        (work / "figures").mkdir()
        for f in work.glob("*.pdf"):
            shutil.copy(f, work / "figures")
        (work / "p.tex").write_text(head + text)
        for _ in range(2):
            r = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "p.tex"],
                cwd=work,
                capture_output=True,
                text=True,
                errors="replace",
            )
            assert r.returncode == 0, r.stdout[-1500:]
        log = (work / "p.log").read_text(errors="replace")
        assert "too large" not in log and "Overfull" not in log, [
            s for s in log.splitlines() if "too large" in s or "Overfull" in s
        ]
        shutil.copy(work / "p.pdf", HERE / f"proof/{name}.pdf")
    gs = ["gs", "-q", "-dNOPAUSE", "-dBATCH"]
    subprocess.run(
        [
            *gs,
            "-sDEVICE=pdfwrite",
            "-sColorConversionStrategy=Gray",
            "-dProcessColorModel=/DeviceGray",
            f"-sOutputFile={HERE}/proof/{name}_grey.pdf",
            str(HERE / f"proof/{name}.pdf"),
        ],
        check=True,
    )
    print(name, r.stdout.split("Output written on ")[1].split("\n")[0])
