"""Numbers in the new guides that do not occur in the paper text (main text and appendix)."""
import re
from pathlib import Path
S = Path("/tmp/claude-1018/s/533246995823/scratchpad")
def norm(s):
    s = s.replace("\\%", "%").replace("{,}", ",").replace("−", "-").replace("--", " to ").replace("$", "").replace("\\,", " ").replace("{", "").replace("}", "")
    return s
paper = norm((S / "stage/main.tex").read_text() + (S / "stage/supplements.tex").read_text())
num = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
have = set(x.lstrip("-") for x in num.findall(paper))
def rows(text):
    for line in text.splitlines():
        if line.startswith("| ") and not line.startswith("| ---"):
            yield line
        elif line.startswith("- ") or (line and line[0].isalpha()):
            yield line
for name in ("CLAIMS.md", "STATUS.md"):
    t = (S / "docs_try" / name).read_text()
    t = t.split("## Revision of 23 December, after the third review")[0] if name == "STATUS.md" else t.split("For reproducibility use")[0]
    print("==", name)
    for r in rows(t):
        first = r if name == "STATUS.md" else r.split(" | ")[0]
        first = re.sub(r"\]\([^)]*\)", "]", first)
        first = re.sub(r"(Figures?|Tables?|Equations?|Appendix|Appendices|Sections?|§)\s*[\w.{}]+(, [\w.]+)*( and [\w.]+)?", "", first)
        miss = [x for x in num.findall(norm(first)) if x.lstrip("-") not in have]
        if miss:
            print(miss, "|", first[:150])
