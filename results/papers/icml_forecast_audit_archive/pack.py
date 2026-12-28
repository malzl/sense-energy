"""Assemble overleaf.zip and replication.zip from the paper folder, same file selection as before."""
import os, re, zipfile
from pathlib import Path
os.chdir("/home/malzn/sense-energy/results/papers/icml_forecast_audit")
text = open("main.tex").read() + open("supplements.tex").read()
figs = sorted({a or b for a, b in re.findall(r"\\fig\{(\w+)\}|figures/(\w+)\.pdf", text)})
def names(z): 
    with zipfile.ZipFile(z) as f: return f.namelist()
over = sorted([n for n in names("overleaf.zip") if not n.startswith("figures/")] + [f"figures/{f}.pdf" for f in figs])
bad = re.compile(rb"malzn|malz|nicolas|googlemail|oxford|/home/|scratchpad|bearer|password", re.I)
new = [str(p) for p in sorted(Path("replication/practice").rglob("*")) if p.suffix in {".py", ".md", ".csv", ".txt", ".json", ".gz"}]
new += ["replication/bias.py", *(str(p) for p in sorted(Path("replication/plans").glob("*.md")))]
new += [str(p) for p in sorted(Path("replication/keep").glob("*")) if p.suffix in {".py", ".md", ".sh"}]
repl = names("replication.zip")
repl += [n for n in new if n not in repl]
for name, files in (("overleaf.zip", over), ("replication.zip", repl)):
    for f in files: assert not bad.search(open(f, "rb").read()), f
    with zipfile.ZipFile(name + ".new", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            i = zipfile.ZipInfo(f, date_time=(2026, 12, 23, 0, 0, 0)); i.external_attr = 0o644 << 16; i.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(i, open(f, "rb").read())
    os.replace(name + ".new", name); print(name, len(files), os.path.getsize(name))
