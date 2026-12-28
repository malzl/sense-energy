"""Rehearse ``update_fig4.py`` on a copy of the current article; writes ``proof/figure4_simple``."""

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "fig3_benchmark"), str(HERE)]
import build_proof as bp  # noqa: E402
import update_fig4  # noqa: E402

REVISION = HERE.parents[1] / "revision"
OUT = HERE / "proof/figure4_simple"

OUT.mkdir(parents=True, exist_ok=True)
bp.PROOF = OUT
with tempfile.TemporaryDirectory() as folder:
    work = Path(folder) / "article"
    shutil.copytree(REVISION, work, ignore=shutil.ignore_patterns("*.zip", "figures_1-6.pdf"))
    update_fig4.apply(work)
    try:
        update_fig4.apply(work)
    except (ValueError, AssertionError):
        print("A second application is refused, as intended")
    else:
        raise RuntimeError("Applied twice")
    print(bp.run([sys.executable, "build.py"], work))
    bp.compile_document(work, "main")
    source = {}
    for job in ("main", "supplements"):
        old, new = (REVISION / f"{job}.tex").read_text(), (work / f"{job}.tex").read_text()
        source[f"{job}.tex"] = hashlib.sha256(old.encode()).hexdigest()
        shutil.copyfile(work / f"{job}.pdf", OUT / f"{job}_proof.pdf")
        (OUT / f"{job}_changes.diff").write_text(bp.changes(old, new))
    number, page = bp.page_of(work, "main", "fig:errors")
    bp.export(OUT / "main_proof.pdf", page, "figure4")
check = dict(article_sha256=source, figure=number, page=page)
(OUT / "build_check.json").write_text(json.dumps(check, indent=2) + "\n")
print(check)
