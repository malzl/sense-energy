"""Rehearse ``integrate.py`` on a copy of the article and build it with the article's own script.

    .venv/bin/python results/experiments/clinical_review/profiles/figure_agent/current/proof_all.py

Writes to ``proof/figures_3_4``: both documents, their sources, every changed line, the changed
display pages in colour and greyscale and ``build_check.json``. Never writes to the article folder.
"""

import hashlib
import json
import re
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [  # fig3_benchmark first: this folder has an older build_proof.py of its own
    str(HERE / "fig3_benchmark"),
    str(HERE),
    str(HERE.parents[5] / "code/scripts/hospital_rolling"),
]
import build_proof as bp  # noqa: E402
import integrate  # noqa: E402
import paper_input_rows as rows  # noqa: E402

REVISION = HERE.parents[1] / "revision"
OUT = HERE / "proof/figures_3_4"
MAIN = {"fig:benchmark": "figure3", "fig:errors": "figure4", "fig:sources": "figure5"}
MAIN |= {"tab:benchmark": "table1", "tab:calendar": "table2"}
TIMEXER = {
    "3e": ("TimeXer", "timexer_history", "timexer_calendar"),
    "5c": ("TimeXer", "timexer_calendar", "timexer_temperature"),
    "5d": ("TimeXer", "timexer_temperature", "timexer_solar"),
}
SUPPLEMENT = {"fig:leads": "supplementary_figure7", "tab:transformer": "supplementary_table13"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bp.PROOF = OUT
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(4) as pool:
        work = Path(folder) / "article"
        shutil.copytree(REVISION, work, ignore=shutil.ignore_patterns("*.zip", "figures_1-6.pdf"))
        integrate.apply(work)
        try:
            integrate.apply(work)
        except (ValueError, AssertionError):
            print("A second application is refused, as intended")
        else:
            raise RuntimeError("Applied twice")
        print(bp.run([sys.executable, "build.py"], work))
        rows.REVISION = work  # the three lines the briefing asks for, tried in memory
        for panel, line in TIMEXER.items():
            rows.PANELS[panel].insert(1, line)
        rows.main()
        jobs = [pool.submit(bp.compile_document, work, job) for job in ("main", "supplements")]
        for j in jobs:
            j.result()
        found, source = {}, {}
        for job, labels in (("main", MAIN), ("supplements", SUPPLEMENT)):
            old, new = (REVISION / f"{job}.tex").read_text(), (work / f"{job}.tex").read_text()
            source[f"{job}.tex"] = hashlib.sha256(old.encode()).hexdigest()
            shutil.copyfile(work / f"{job}.pdf", OUT / f"{job}_proof.pdf")
            (OUT / f"{job}_proof.tex").write_text(new)
            (OUT / f"{job}_changes.diff").write_text(bp.changes(old, new))
            for label, stem in labels.items():
                number, page = bp.page_of(work, job, label)
                shown = dict(re.findall(r"\\DisplayNumber\{([^}]+)\}\{(\d+)\}", new))[label]
                assert shown == str(number), (label, shown, number)
                found[stem] = dict(number=number, page=page)
                pool.submit(bp.export, OUT / f"{job}_proof.pdf", page, stem)
    check = dict(article_sha256=source, displays=found)
    (OUT / "build_check.json").write_text(json.dumps(check, indent=2) + "\n")
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
