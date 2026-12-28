"""references.bib with corrected entries and only the ones that are cited."""
import re
B = "/tmp/claude-1018/s/533246995823/scratchpad/draft/"
OLD = "/home/malzn/sense-energy/results/papers/icml_forecast_audit/references.bib"
NEW = "/tmp/claude-1018/s/533246995823/scratchpad/refs/new.bib"


def entries(text):
    out, i = {}, 0
    while (i := text.find("@", i)) >= 0:
        k = text.index("{", i)
        depth, j = 1, k + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        out[text[k + 1 : text.index(",", k)].strip()] = text[i:j]
        i = j
    return out


bib = entries(open(OLD).read()) | entries(open(NEW).read()) | entries(open(B + "bib_new.bib").read())
bib["sarkar2025"] = """@inproceedings{sarkar2025,
  author = {Sarkar, Suproteem K. and Vafa, Keyon},
  title = {Lookahead Bias in Pretrained Language Models},
  booktitle = {ICML Workshop DIG-BUGS: Data in Generative Models (The Bad, the Ugly, and the Greats)},
  year = {2025},
  url = {https://openreview.net/forum?id=fn9cJkB86T}
}"""
bib["efron1986"] = bib["efron1986"].replace("  year = {1986}\n", "  year = {1986},\n  doi = {10.1080/01621459.1986.10478291}\n")
bib["carlini"] = bib["carlini"].replace("Tramèr", "Tram{\\`e}r")
tex = "".join(open(B + f"paper/{n}.tex").read() for n in ("main", "supplements"))
used = {k.strip() for g in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex) for k in g.split(",")}
missing = used - bib.keys()
assert not missing, missing
open(B + "paper/references.bib", "w").write("\n\n".join(bib[k] for k in bib if k in used) + "\n")
print(len(used), "entries;", "non-ASCII:", [k for k in used if not bib[k].isascii()])
