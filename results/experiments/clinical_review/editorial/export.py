"""Verify the display tables and produce portable source and local review archives."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from check_tables import run as verify

HERE = Path(__file__).resolve().parent
D = HERE / "draft"
BASE = HERE.parent
REV = BASE / "revision"
ROOT = HERE.parents[3]
PAPER = ROOT / "results/papers/clinical_forecasting"
CODE = ROOT / "code/scripts/hospital_forecast_v2"


def pack(name, items):
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / name
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
            for dest, content in sorted(items.items()):
                z.writestr(dest, content)
        with ZipFile(path) as z:
            assert z.testzip() is None
            assert len(z.namelist()) == len(items)
        path.replace(HERE / name)
    print(f"{name} contains {len(items)} files")


def source():
    inputs = [
        D / k
        for k in (
            "main.tex",
            "supplements.tex",
            "additional_results.tex",
            "naturemagnourl.bst",
            "references.bib",
            "README.md",
            "BUILD.md",
            "build.py",
            "supplementary_data_1.csv",
            "supplementary_data_2.csv",
        )
    ]
    panels = set()
    for f in D.glob("*.tex"):
        body = "\n".join(
            line for line in f.read_text().splitlines() if not line.lstrip().startswith("%")
        )
        panels.update(re.findall(r"\\panel(?:\[[^]]*\])?\{[^}]*\}\{([^}]+)\}", body))
        panels.update(
            re.findall(r"\\includegraphics(?:\[[^]]*\])?\{figures/([\w.-]+)\.pdf\}", body)
        )
    inputs.extend(D / "figures" / (stem + ".pdf") for stem in sorted(panels))
    data = {p.relative_to(D).as_posix(): p.read_bytes() for p in inputs}
    pack("nhs_hospital_forecasting_overleaf.zip", data)
    pack("manuscript_source.zip", data)
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(HERE / "nhs_hospital_forecasting_overleaf.zip") as z:
            z.extractall(tmp)
        subprocess.run([sys.executable, "build.py"], cwd=tmp, check=True)
        for doc in ("main", "supplements"):
            pdf = doc + ".pdf"
            assert (D / pdf).is_file()
            print(pdf, "rebuilt from exported source", (Path(tmp) / pdf).stat().st_size, "bytes")


def software():
    # Allow only source, documentation and specific aggregate outputs.
    checked = json.loads((REV / "checks.json").read_text())
    for k, target in checked["draft_sha256"].items():
        assert hashlib.sha256((D / k).read_bytes()).hexdigest() == target, (
            "Rerun revision/reproduce.sh pack"
        )
    files = [
        ROOT / "LICENSE",
        REV / "METHODS.md",
        REV / "checks.json",
        REV / "reproduce.sh",
        D / "supplementary_data_2.csv",
        D / "main.tex",
        D / "supplements.tex",
        D / "additional_results.tex",
        D / "README.md",
        D / "supplementary_data_1.csv",
        D / "BUILD.md",
    ]
    for folder in (
        "revision",
        "window",
        "electrification",
        "checks",
        "calibration",
        "direct",
        "dependence",
        "timing",
    ):
        files.extend((BASE / folder).glob("*.py"))
    files.extend(
        HERE / name
        for name in (
            "framework_e.py",
            "storage_figure.py",
            "decision_comparison.py",
            "check_tables.py",
        )
    )
    for folder in (CODE, PAPER / "hierarchy", PAPER / "analysis", PAPER / "focused/figure_code"):
        files.extend(
            f
            for f in folder.glob("*.py")
            if f.stem not in {"meta_framework_e", "preview", "steering", "warning"}
        )
    files.extend(
        ROOT / "code/src/sense_energy" / s
        for s in ("__init__.py", "visualization/__init__.py", "visualization/style.py")
    )
    files.extend(
        PAPER.parent / "advance_information_ncomms/figures" / s for s in ("_paper.py", "_fig1.py")
    )
    files.extend((D / "figures").glob("storage_*_data.csv"))
    files.extend(
        REV / k
        for k in ("counts.json", "nn_calendar_fit.json", "nn_weather_fit.json", "tree_fit.json")
    )
    files.extend(REV / k for k in checked["files"])
    data = {"README.md": (HERE / "SOFTWARE.md").read_bytes()}
    for f in files:
        assert f.suffix in {".tex", ".md", ".py", ".csv", ".json", ".sh"} or f.name == "LICENSE", f
        assert "private" not in f.parts
        payload = f.read_bytes()
        if f.suffix == ".py":
            payload = payload.replace(b"/home/malzn/sense-energy/", b"./").replace(
                b"/home/malzn/", b"~/"
            )
            compile(payload, f.name, "exec")
        data[f.relative_to(ROOT).as_posix()] = payload
    data["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(data.items())
    ).encode()
    pack("supplementary_software.zip", data)
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(HERE / "supplementary_software.zip") as z:
            z.extractall(tmp)
        subprocess.run(
            [sys.executable, str(HERE.relative_to(ROOT) / "check_tables.py")], cwd=tmp, check=True
        )


if __name__ == "__main__":
    verify()
    source()
    software()
