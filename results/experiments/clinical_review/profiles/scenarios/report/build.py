"""Builds report.pdf from report.tex, the preamble of the live article (read only) and the panels in ../figures/out."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[1] / "revision"
PANELS = HERE.parent / "figures/out"
NAMES = {"Acute, without CHP": "Acute hospitals without CHP", "Acute, with CHP": "Acute hospitals with CHP", "Other inpatient": "Other inpatient sites", "Other clinical": "Other clinical sites"}  # fmt: skip


def table():
    t = pd.read_csv(HERE.parent / "scenario_changes.csv")
    t = t[t.lead.eq(0) & t.issues.eq("all") & t.days.eq("extreme")]
    out = []
    for outcome, title in (("mean", "Mean demand"), ("peak", "Daily peak")):
        out.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
        for g, name in NAMES.items():
            cells = [name]
            for event in ("s2026", "w2010"):
                for model in ("relation", "large"):
                    r = t[t.outcome.eq(outcome) & t.group.eq(g) & t.scenario.eq(event) & t.model.eq(model)].iloc[0]
                    cells.append(f"{r.change:.1f} ({r.lo:.1f} to {r.hi:.1f})".replace("-", "$-$"))
            out.append(" & ".join(cells) + "\\\\")
    return "\n".join(out)


def new_hospital():
    t = pd.read_csv(HERE.parent / "new_hospital.csv")
    t = t[t.outcome.eq("y") & t.group.eq("Without acute CHP")].set_index(["season", "scheme"])
    names = {"own other seasons": "Same hospital, other seasons", "other hospitals": "Other hospitals of the group", "other trusts": "Hospitals of other trusts", "other trusts, other seasons": "Hospitals of other trusts, other seasons"}  # fmt: skip
    s, w = (t.loc[(x, "other trusts")] for x in ("summer", "winter"))
    out = [f"Measured & {s.measured:.1f} & & {w.measured:.1f} & \\\\"]
    for k, name in names.items():
        s, w = (t.loc[(x, k)] for x in ("summer", "winter"))
        out.append(f"{name} & {s.predicted:.1f} & {s.error:.1f} & {w.predicted:.1f} & {w.error:.1f}\\\\")
    out.append(f"No reaction to temperature & 0.0 & {s.error_no_reaction:.1f} & 0.0 & {w.error_no_reaction:.1f}\\\\")
    return "\n".join(out)


live = (LIVE / "main.tex").read_text()
head = live[: live.index("\\begin{document}")]
head = re.sub(r"\\DisplayNumber\{[^}]*\}\{\d+\}\n", "", head)
head = head.replace("Probabilistic forecasting of hospital electricity demand across England", "Hospital electricity demand in extreme heat and cold")  # fmt: skip
head += "\\usepackage{enumitem}\n"
body = (HERE / "report.tex").read_text().replace("%TABLE%", table()).replace("%NEWHOSPITAL%", new_hospital())
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "figures").mkdir()
    for name in set(re.findall(r"\\panel\{\w\}\{(\w+)\}", body)) | {"response_key"}:
        shutil.copy(PANELS / f"{name}.pdf", work / "figures")
    (work / "report.tex").write_text(head + body)
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=work, capture_output=True, text=True, errors="replace")  # fmt: skip
        assert r.returncode == 0, r.stdout[-2500:]
    log = (work / "report.log").read_text(errors="replace")
    print("\n".join(s for s in log.splitlines() if "Overfull" in s or "too large" in s or "undefined" in s or "Output written" in s))
    shutil.copy(work / "report.pdf", HERE)
