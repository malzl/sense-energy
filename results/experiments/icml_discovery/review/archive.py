"""Package the British replication separately from the internal research supplement."""

from pathlib import Path
import ast
import csv
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED
import re
import sys

J = Path(__file__).resolve().parents[1]


def audit(path):
    if path.is_symlink() or any(
        v.startswith(".") or v == "__pycache__" for v in path.relative_to(J).parts
    ):
        return False
    if path.suffix not in {".py", ".sh", ".csv", ".md", ".tex", ".pdf", ".txt", ".json"}:
        return False
    if path.suffix == ".pdf":
        return path.parent in (J, J / "review")
    if path.suffix in (".json", ".txt"):
        return path.parent == J / "reproduce_gb"
    if path.suffix == ".py":
        ast.parse(path.read_text())
    if path.suffix == ".csv":
        with path.open() as f:
            data = csv.reader(f)
            head = next(data)
            forbidden = {
                "j",
                "trust",
                "site",
                "meter",
                "mpan",
                "mpxn",
                "latitude",
                "longitude",
                "postcode",
                "site_id",
                "meter_id",
                "nhs_number",
                "id",
                "original_mpan",
            }
            assert not (set(h.lower() for h in head) & forbidden), path
            for line in data:
                assert len(line) == len(head), path
    return True


def pack(src, name, root):
    paths = sorted(p for p in src.rglob("*") if p.is_file() and audit(p))
    with ZipFile(J / name, "w", compression=ZIP_DEFLATED, compresslevel=7) as z:
        sha = []
        for p in paths:
            rel = str(p.relative_to(src))
            data = p.read_bytes()
            sha.append(hashlib.sha256(data).hexdigest() + "  " + rel)
            z.writestr(root + "/" + rel, data)
        z.writestr(root + "/SHA256SUMS", "\n".join(sha) + "\n")
    with ZipFile(J / name) as z:
        assert z.testzip() is None
        for line in z.read(root + "/SHA256SUMS").decode().splitlines():
            digest, rel = line.split("  ", 1)
            assert hashlib.sha256(z.read(root + "/" + rel)).hexdigest() == digest
    print(name, len(paths), "files checked", round((J / name).stat().st_size / 1.0e6, 2), "MB")


if __name__ == "__main__":
    pack(J / "reproduce_gb", "british_replication.zip", "reproduce_gb")
    if "--replication-only" not in sys.argv:
        assert (J / "update/scores/long_coverage.csv").is_file()
        assert (J / "review/long_result.tex").read_text().count("paired difference")
        pack(J, "research_supplement.zip", "icml_discovery")
