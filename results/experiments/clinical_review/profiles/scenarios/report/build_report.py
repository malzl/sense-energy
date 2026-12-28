"""Builds figure_report.pdf: text, the five new figures and the two earlier scenario figures, with the layout of the live article (read only)."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
live = (HERE.parents[1] / "revision/main.tex").read_text()
head = live[: live.index("\\begin{document}")]
text = (HERE / "figure_report.tex").read_text()
spells = HERE / "spells_text.tex"
text = text.replace("%SPELLS%", spells.read_text().strip() if spells.exists() else "\\textbf{Spells: runs not finished.}")
for key, name in (("%ATTRIBUTION%", "attribution_text"), ("%RISK%", "risk_text"), ("%ATTRIBUTIONFIGURE%", "attribution_figure"), ("%RISKFIGURE%", "risk_figure"), ("%CITY%", "city_text"), ("%BUILDINGS%", "building_text"), ("%CITYFIGURE%", "city_figure"), ("%BUILDINGFIGURE%", "building_figure"), ("%DETAIL%", "detail_text")):
    f = HERE / f"{name}.tex"
    text = text.replace(key, (" " if name == "detail_text" else "") + f.read_text().strip() if f.exists() else "")
old = (HERE / "main_figure.tex").read_text().replace("%UNSEEN%", "\\panel{f}{main_unseen}").replace("%UNSEENCAPTION%", (HERE / "unseen_caption.tex").read_text().strip())
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "figures").mkdir()
    for f in [*(HERE.parent / "figures/out").glob("main_*.pdf"), *(HERE.parent / "figures/out").glob("rep_*.pdf"), *(HERE.parent / "figures/out").glob("city_*.pdf")]:
        shutil.copy(f, work / "figures")
    more = "" if "booktabs" in head else "\\usepackage{booktabs}\n"
    (work / "proof.tex").write_text(head + more + "\\begin{document}\n\\nolinenumbers\n" + text + old + "\\end{document}\n")
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "proof.tex"], cwd=work, capture_output=True, text=True, errors="replace")
    log = [line for line in r.stdout.splitlines() if re.match(r"!|Overfull|LaTeX Warning", line) or "missing" in line or "Float too large" in line]
    print("\n".join(log[:15]) or "no warnings", "|", next((line for line in r.stdout.splitlines() if "Output written" in line), "no output"))
    shutil.copy(work / "proof.pdf", HERE / "figure_report.pdf")
