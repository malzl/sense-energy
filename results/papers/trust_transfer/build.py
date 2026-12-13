"""Build transfer_paper.pdf and optionally its editable Word companion.

Run `python build.py` for the typeset manuscript. Add `--word` to export a
DOCX from the same LaTeX source. The Word export needs Pandoc 3 and pypdfium2.
Use `--pandoc /path/to/pandoc` if the executable is outside PATH.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def build_pdf(source: Path, work: Path) -> Path:
    command = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        f"-output-directory={work}",
        source.name,
    ]
    for _ in range(2):
        proc = subprocess.run(
            command, cwd=source.parent, capture_output=True, encoding="utf-8", errors="replace"
        )
        if proc.returncode:
            raise RuntimeError(f"pdflatex failed:\n{proc.stdout[-4000:]}\n{proc.stderr}")
    return work / source.with_suffix(".pdf").name


def elements(node):
    """Visit Pandoc elements in document order, including those inside floats."""
    if isinstance(node, dict):
        if "t" in node:
            yield node
        for value in node.values():
            yield from elements(value)
    elif isinstance(node, list):
        for item in node:
            yield from elements(item)


def build_word(source: Path, work: Path, pandoc: str) -> Path:
    import pypdfium2 as pdfium

    parsed = subprocess.run(
        [pandoc, "--from=latex-latex_macros", "--to=json", source.name],
        cwd=source.parent,
        check=True,
        capture_output=True,
    )
    doc = json.loads(parsed.stdout)
    counts = {"Table": 0, "Figure": 0}
    for node in elements(doc["blocks"]):
        kind = node["t"]
        if kind in counts:
            # Word captions use a native sequence field to keep their numbers
            # editable and updateable when a figure or table moves.
            caption = node["c"][1][1]
            if caption:
                counts[kind] += 1
                field = (
                    f'<w:fldSimple w:instr=" SEQ {kind} "><w:r><w:t>{counts[kind]}</w:t>'
                    "</w:r></w:fldSimple>"
                )
                caption[0]["c"][:0] = [
                    {"t": "Str", "c": kind},
                    {"t": "Space"},
                    {"t": "RawInline", "c": ["openxml", field]},
                    {"t": "Str", "c": "."},
                    {"t": "Space"},
                ]
        if kind != "Image":
            continue
        target = node["c"][2]
        path = source.parent / target[0]
        if path.suffix.lower() != ".pdf":
            continue
        png = work / f"{path.stem}.png"
        with pdfium.PdfDocument(path) as pdf:
            if len(pdf) != 1:
                raise ValueError(f"Expected a single-page figure: {path}")
            pdf[0].render(scale=5).to_pil().save(png, dpi=(360, 360))
        target[0] = str(png)

    output = work / source.with_suffix(".docx").name
    subprocess.run(
        [
            pandoc,
            "--from=json",
            "--to=docx",
            "--table-caption-position=below",
            f"--output={output}",
        ],
        input=json.dumps(doc).encode(),
        cwd=source.parent,
        check=True,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).with_name("transfer_paper.tex")
    )
    parser.add_argument("--word", action="store_true", help="Also build an editable Word document")
    parser.add_argument("--pandoc", default="pandoc", help="Pandoc executable for the Word export")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    pandoc = shutil.which(args.pandoc)
    if args.word and pandoc is None:
        parser.error("Word export needs Pandoc 3. Set --pandoc to its executable path.")
    with tempfile.TemporaryDirectory(dir=source.parent, prefix=".build-") as temp:
        work = Path(temp)
        outputs = [build_pdf(source, work)]
        if args.word:
            outputs.append(build_word(source, work, str(pandoc)))
        for output in outputs:
            dest = source.parent / output.name
            output.replace(dest)
            print(dest)


if __name__ == "__main__":
    main()
