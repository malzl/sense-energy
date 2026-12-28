"""Style checks of the rewritten text against the user's guide. python check_style.py FOLDER OLD_FOLDER"""
import re, sys
from pathlib import Path
new = (Path(sys.argv[1]) / "main.tex").read_text()
old = (Path(sys.argv[2]) / "main.tex").read_text() + (Path(sys.argv[2]) / "supplements.tex").read_text()
main = new[new.index("\\section{Main}"):new.index("\\section{Methods}")]
disc = main[main.index("\\section{Discussion}"):]
res = main[:main.index("\\section{Discussion}")]
meth = new[new.index("\\section{Methods}"):new.index("\\section{Acknowledgements}")]
strip = lambda s: re.sub(r"\\begin\{tabular\*\}.*?\\end\{tabular\*\}", "", s, flags=re.S)
def plain(s):
    s = strip(s); s = re.sub(r"(?<!\\)%.*", "", s); s = re.sub(r"\\begin\{figure\}.*?(?=\\caption)|\\label\{[^}]*\}|\\end\{figure\}|\\vspace\{[^}]*\}", "\n\n", s, flags=re.S); s = re.sub(r"~?\\cite\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:sub)*section\{([^}]*)\}", r"\1.\n\n", s)
    s = re.sub(r"\\(textbf|emph|textit)\{([^}]*)\}", r"\2", s); s = re.sub(r"\\newline", " ", s)
    s = re.sub(r"Figs?\.~", "Fig ", s); s = s.replace("i.e.,", "ie").replace("e.g.,", "eg").replace("et al.\\", "et al")
    s = re.sub(r"\\(suppref|ref)\{[^}]*\}", "1", s); return s.replace("\\,", " ").replace("~", " ").replace("$", "").replace("\\%", "%")
print("Supplementary in Main/Results:", len(re.findall("Supplementary", res)), "| Methods and data:", len(re.findall("Supplementary|suppref|Method details", meth)))
caps = "\n".join(re.findall(r"\\caption\{.*?\n\\label", new, re.S))
print("licence or supplier text in captions/main:", re.findall(r"CC BY|Crown|Contains|copyright|supplied by|Oxford Partnership", res + caps))
print("genitives:", [m for m in re.findall(r"\b\w+(?:'s|s')\b[^\n]{0,25}", plain(main + meth))])
bad = r"\b(tapestry|critical\w*|credible|operationali[sz]e|backbone|significant\w*|crucial\w*|notabl\w*|moreover|delve|leverag\w*|robustly|showcase|underscore\w*|pivotal|landscape|seamless|rather than|very|really|clearly|footfall|imports?|public holiday\w*|meter history|calendar.day|daily maxim\w*|mean power|service group)\b"
from collections import Counter
print("words to check:", Counter(m.lower() for m in re.findall(bad, plain(main + meth), re.I)))
sents = [x.strip() for x in re.split(r"(?<=[.?!])\s+(?=[A-Z])", plain(res + disc)) if len(x.split()) > 3]
long = [x for x in sents if len(x.split()) > 32]
print("sentences", len(sents), "mean words", round(sum(len(x.split()) for x in sents) / len(sents), 1), "| over 32 words:", len(long)); [print("   ", len(x.split()), x[:150]) for x in long]
print("start with -ing:", [x[:60] for x in sents if re.match(r"[A-Z]\w+ing\b", x)][:9])
print("participle clauses:", re.findall(r", (?:\w+ )?(?:resulting|leading|making|showing|allowing|suggesting|using|indicating|causing)[^.]{0,40}", plain(res + disc)))
paras = [p for p in plain(res + disc).split("\n\n") if len(p.split()) > 40 and "begin{" not in p]
print("paragraph words:", [len(p.split()) for p in paras])
nums = lambda s: set(re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", s.replace("{,}", ",")))
have = nums(plain(old)) | nums(old)
print("numbers not in the old article or supplement:", sorted(nums(plain(main)) - have))
b = lambda t: len(re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", "", t, flags=re.S).split())
i = main.index("\\section{Results}")
print("words: introduction", b(main[:i]), "results", b(main[i:main.index("\\section{Discussion}")]), "discussion", b(disc))
for m in re.finditer(r"\\label\{(fig:\w+)\}", new):
    c = new[new.rfind("\\caption{", 0, m.start()):m.start()]; print("  caption", m[1], len(plain(c).split()), end=";")
print()
