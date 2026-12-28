"""Builds main_figure.pdf: the proposed main figure with its caption, on a page with the layout of the live article (read only)."""

import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[1] / "revision"
live = (LIVE / "main.tex").read_text()
head = live[: live.index("\\begin{document}")]
body, panel = (HERE / "main_figure.tex").read_text(), (HERE.parent / "figures/out/main_unseen.pdf").exists()
body = body.replace("%UNSEEN%", "\\panel{f}{main_unseen}" if panel else "").replace("%UNSEENCAPTION%", (HERE / "unseen_caption.tex").read_text().strip() if panel else "")
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "figures").mkdir()
    for f in (HERE.parent / "figures/out").glob("main_*.pdf"):
        shutil.copy(f, work / "figures")
    (work / "proof.tex").write_text(head + "\\begin{document}\n\\nolinenumbers\n\\setcounter{figure}{7}\n" + body + "\\end{document}\n")
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "proof.tex"], cwd=work, capture_output=True, text=True, errors="replace")
    log = [line for line in r.stdout.splitlines() if line.startswith(("!", "Overfull", "LaTeX Warning")) or "missing" in line]
    print("\n".join(log[:12]) or "no warnings", "|", next((line for line in r.stdout.splitlines() if "Output written" in line), "no output"))
    shutil.copy(work / "proof.pdf", HERE / "main_figure.pdf")
