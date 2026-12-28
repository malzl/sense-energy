"""Package the anonymous TeX and optional code and confirm the build from a clean directory."""

import os
import re
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pypdfium2 as pdfium
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def package(name, names):
    dest = ROOT / name
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for path in sorted(names):
            name = str(path.relative_to(ROOT))
            if path.suffix not in (".pdf", ".sty", ".bst"):
                data = path.read_text().lower()
                assert not any(
                    term in data
                    for term in ("/home/", "/tmp/", "@said.", "site_id", "meter_id", "oxford.edu")
                )
            z.write(path, name)
    print(dest.name, dest.stat().st_size)
    return dest


def check_pdf(path):
    d = PdfReader(path)
    assert d.metadata.author == "Anonymous Authors"
    assert 0 < path.stat().st_size < 50000000
    assert len(d.pages) == 22
    texts = [pg.extract_text() for pg in d.pages]
    assert all(len(s) > 500 and "??" not in s for s in texts)
    assert "Discussion and conclusion" in texts[7] and "Impact Statement" in texts[8]
    assert "AI Disclosure Statement" in texts[8] and "References" in texts[8]
    assert "Forecast error for a smooth Gaussian process" in texts[10]
    assert "Information about levels and changes" in texts[20]
    assert len(d.outline[-1]) == 9
    for target in d.outline[:-1] + d.outline[-1]:
        assert 0 <= d.get_destination_page_number(target) < len(texts)
    targets = set(d.named_destinations)
    assert len([k for k in targets if k.startswith("cite.")]) == 26
    for page in d.pages:
        for annot in page.get("/Annots", []):
            action = annot.get_object().get("/A", {})
            if action.get("/S") == "/GoTo" and isinstance(action.get("/D"), str):
                assert action["/D"] in targets

    def fonts(resources):
        for font in resources.get("/Font", {}).values():
            f = font.get_object()
            assert f.get("/Subtype") != "/Type3"
            for item in f.get("/DescendantFonts", [f]):
                descriptor = item.get_object()["/FontDescriptor"]
                assert any(k in descriptor for k in ["/FontFile", "/FontFile2", "/FontFile3"])
        for obj in resources.get("/XObject", {}).values():
            x = obj.get_object()
            if "/Resources" in x:
                fonts(x["/Resources"])

    for page in d.pages:
        fonts(page["/Resources"])
    assert not re.search(
        r"oxford\.edu|/home/|/tmp/|[A-Za-z]+@[a-z]+\.ac\.uk",
        str(d.metadata) + "\n".join(texts),
        flags=re.I,
    )
    return texts


def command(args, loc):
    env = os.environ.copy()
    for name in ["PYTHONPATH", "TEXINPUTS", "BIBINPUTS", "BSTINPUTS"]:
        env.pop(name, None)
    a = subprocess.run(
        args, cwd=loc, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if a.returncode:
        print(a.stdout[-2200:])
        a.check_returncode()


def render(path):
    doc = pdfium.PdfDocument(path)
    return [sha256(p.render(scale=1.0).to_pil().tobytes()).hexdigest() for p in doc]


def run():
    tex = package(
        "icml2027_source.zip",
        [
            ROOT / n
            for n in (
                "main.tex",
                "supplements.tex",
                "references.bib",
                "algorithm.sty",
                "algorithmic.sty",
                "fancyhdr.sty",
                "icml2027.sty",
                "icml2027.bst",
            )
        ]
        + list((ROOT / "figures").glob("*.pdf")),
    )
    directory = ROOT / "analysis"
    code = package(
        "reproduction.zip",
        [directory / n for n in ["figures.py", "verify.py", "tables.py"]]
        + list(directory.glob("*.csv"))
        + list((ROOT / "reproduction").glob("*.py"))
        + [ROOT / "reproduction" / "README.md"],
    )
    original = check_pdf(ROOT / "main.pdf")
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        with ZipFile(tex) as z:
            z.extractall(work)
        pdf = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        for argv in [pdf, ["bibtex", "main"], pdf, pdf]:
            command(argv, work)
        log = (work / "main.log").read_text(errors="replace")
        assert not any(
            t in log for t in ["Overfull", "Warning:", "Missing character", "undefined references"]
        )
        assert original == check_pdf(work / "main.pdf")
        assert render(work / "main.pdf") == render(ROOT / "main.pdf")
        print("Identical manuscript and rendering on all pages. All fonts embedded.")
        with ZipFile(code) as z:
            z.extractall(work / "code")
        for script in [
            "reproduction/checks.py",
            "analysis/verify.py",
            "analysis/figures.py",
            "analysis/tables.py",
            "reproduction/synthetic.py",
        ]:
            command([sys.executable, "-B", script], work / "code")
        for chart in (work / "figures").glob("*.pdf"):
            assert render(chart) == render(work / "code" / "figures" / chart.name)
        print("Standalone checks passed. All five figures reproduced.")


if __name__ == "__main__":
    run()
