"""Put the rewritten text, captions and relabelled panels into a copy of the article. Run once per folder.

    python apply_rewrite.py FOLDER      every anchor must occur exactly once, otherwise nothing is written

body.tex holds the text from "Main" to the end of the finished Results; %%FIG label%% and %%TABLE label%%
mark the floats. Panels, rows and scores come from FOLDER/main.tex unchanged, captions from cap_*.tex.
"""

import re
import shutil
import sys
from pathlib import Path

from methods_edits import PAIRS

HERE = Path(__file__).resolve().parent
folder = Path(sys.argv[1])
old = (folder / "main.tex").read_text()


def swap(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:110])
    return s.replace(a, b)


def floats(kind):
    found = {}
    for block in re.findall(rf"\\begin\{{{kind}\}}.*?\\end\{{{kind}\}}", old, re.S):
        label = re.search(r"\\label\{(.*?)\}", block)[1]
        i, j = block.index("\\caption{"), block.index("\\label{")
        text = (HERE / f"cap_{label.replace(':', '_').removeprefix('fig_')}.tex").read_text()
        assert text.count("{") == text.count("}"), label
        found[label] = block[:i] + text + block[j:]
    return found


figures, tables = floats("figure"), floats("table")
assert len(figures) == 8 and sorted(tables) == ["tab:benchmark", "tab:calendar", "tab:localweather"]
tables["tab:calendar"] = swap(tables["tab:calendar"], "Model & Meter history (\\%)", "Model & Meter readings (\\%)")
body = (HERE / "body.tex").read_text()
for kind, blocks in (("FIG", figures), ("TABLE", tables)):
    for label, block in blocks.items():
        body = swap(body, f"%%{kind} {label}%%", block)
assert "%%" not in body.replace("\\%%", "")

start = old.index("\\section{Main}")
part3 = old.index("% Placeholder subsections for the scenario analysis.")
disc, meth = old.index("\\section{Discussion}"), old.index("\\section{Methods}")
tail = old[meth:]
for a, b in PAIRS:
    tail = swap(tail, a, b)
head = old[:start]
for a, b in [
    ("We combine them with footfall data from mobile phones, realised weather,", "We combine them with daily visits estimated from mobile phone data, realised weather,"),
    ("across locations, seasons, weather and footfall.", "across locations, seasons, weather and visits."),
    ("At weekends, footfall decreased by 45\\%", "At weekends, visits decreased by 45\\%"),
    ("\\captionsetup{font=footnotesize,labelfont=bf", "\\captionsetup{font=scriptsize,labelfont=bf"),  # 8 pt: longer captions
    ("pdfsubject={Half-hourly electricity imports and probabilistic forecasts", "pdfsubject={Half-hourly grid demand and probabilistic forecasts"),
]:
    head = swap(head, a, b)
new = head + body + old[part3:disc] + (HERE / "discussion.tex").read_text() + "\n" + tail

bib = (folder / "references.bib").read_text()
extra = (HERE / "new_references.bib").read_text()
for key in re.findall(r"@\w+\{(\w+),", extra):
    assert f"{{{key}," not in bib, key
(folder / "main.tex").write_text(new)
(folder / "references.bib").write_text(bib.rstrip("\n") + "\n" + extra)
for p in sorted((HERE / "out").glob("*.pdf")):
    assert (folder / "figures" / p.name).exists(), p.name
    shutil.copy(p, folder / "figures" / p.name)
print("Rewritten text, captions and", len(list((HERE / "out").glob("*.pdf"))), "relabelled panels in", folder)
