"""Replace the abstract in FOLDER/main.tex by captions/abstract.tex (22 December 2026)."""

import re
import sys
from pathlib import Path

folder = Path(sys.argv[1])
new = (Path(__file__).resolve().parent / "captions/abstract.tex").read_text().strip()
text = new.split("\\textit{[")[0].replace("\\%", "%")
sentences = re.split(r"(?<=[.])\s+(?=[A-Z])", text.strip())
print(
    len(text.split()),
    "words without the placeholder, longest sentence",
    max(len(s.split()) for s in sentences),
)
assert len(text.split()) <= 200 and max(len(s.split()) for s in sentences) <= 25
head, tail = "{\\fontsize{12}{17}\\selectfont\\noindent ", "\\par}\n\\vfill"
tex = (folder / "main.tex").read_text()
assert tex.count(head) == 1
i = tex.index(head) + len(head)
(folder / "main.tex").write_text(tex[:i] + new + tex[tex.index(tail, i) :])
