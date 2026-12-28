"""Builds second_report.pdf from second_report.tex, the preamble of the live article (read only) and finished panels.

Panels: ../figures/out, ../clusters/figures and ../places/figures. Numbers in the text are written as \\val{file|query|column|format}
and filled from the tables, so that text and figures cannot differ. \\ci{...}\\% gives "x% (lo to hi)".
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HOME, LIVE = HERE.parent, HERE.parents[1] / "revision"
FOLDERS = [HOME / "figures/out", HOME / "clusters/figures", HOME / "places/figures"]
CACHE = {}


def row(spec):
    name, query, *rest = spec.replace("\\_", "_").split("|")
    if name not in CACHE:
        CACHE[name] = pd.read_csv(HOME / f"{name}.csv")
    r = CACHE[name].query(query)
    assert len(r) == 1, (spec, len(r))
    return r.iloc[0], rest


def number(x, f):
    s = format(abs(x) if f.startswith("a") else x, f.lstrip("a"))
    return s.replace("-", "$-$")


def val(m):
    r, (col, f) = row(m[1])
    return number(r[col], f)


def ci(m):
    r, (cols, f) = row(m[1])
    x, lo, hi = (r[c] for c in cols.split(","))
    if f.startswith("a") and x < 0:
        lo, hi = hi, lo
    return f"{number(x, f)}{m[2] or ''} ({number(lo, f)} to {number(hi, f)})"


live = (LIVE / "main.tex").read_text()
head = live[: live.index("\\begin{document}")]
head = re.sub(r"\\DisplayNumber\{[^}]*\}\{\d+\}\n", "", head)
head = head.replace("Probabilistic forecasting of hospital electricity demand across England", "Hospital electricity demand in extreme weather, from single meters to regions")
head += "\\usepackage{enumitem}\n"
body = (HERE / "second_report.tex").read_text()
for part in re.findall(r"%([A-Z]+)%", body):
    f = HERE / f"part_{part.lower()}.tex"
    body = body.replace(f"%{part}%", f.read_text() if f.exists() else "")
body = re.sub(r"\\val\{([^}]*)\}", val, body)
body = re.sub(r"\\ci\{([^}]*)\}(\\%)?", ci, body)
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "figures").mkdir()
    for name in set(re.findall(r"\\panel\{\w\}\{(\w+)\}", body)) | set(re.findall(r"\\single\{(\w+)\}", body)):
        source = next(f / f"{name}.pdf" for f in FOLDERS if (f / f"{name}.pdf").exists())
        shutil.copy(source, work / "figures")
    (work / "report.tex").write_text(head + "\\newcommand{\\single}[1]{\\includegraphics{figures/#1.pdf}}\n" + body)
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=work, capture_output=True, text=True, errors="replace")
        assert r.returncode == 0, r.stdout[-2500:]
    log = (work / "report.log").read_text(errors="replace")
    print("\n".join(s for s in log.splitlines() if "Overfull" in s or "too large" in s or "undefined" in s or "Output written" in s))
    shutil.copy(work / "report.pdf", HERE / "second_report.pdf")
