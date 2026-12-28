"""Generate a short review note in a separate build directory from the aggregate tables."""

from pathlib import Path
import sys, subprocess
import pandas as pd
from summarise import C, TASKS, row, aggregate

work = Path(sys.argv[1])
work.mkdir(parents=True, exist_ok=True)
preview = "--preview" in sys.argv
s = (C / "evidence_template.tex").read_text()
a, b, c = [], [], []


def line(x):
    return " & ".join(x) + r"\\"


def fmt(x):
    return f"{x:.2f}"


def d(x):
    return f"{x:+.2f}" if abs(x) >= 0.005 else "0.00"


for i, (task, panel) in enumerate(TASKS.items()):
    if i == 3:
        a.append(r"\midrule")
        c.append(r"\midrule")
    ctrl = pd.read_csv(C / "controls" / (task + ".csv"))
    if i < 4:
        b.append(
            line(
                [panel]
                + [
                    fmt(row(ctrl, name)["mean"])
                    for name in ["zero_1", "zero_2", "zero_4", "zero_8", "coordinates"]
                ]
            )
        )
    try:
        cols, paired, allrows = aggregate(task)
    except FileNotFoundError:
        if not preview:
            raise
        a.append(line([panel] + ["---"] * 6))
        c.append(line([panel] + ["---"] * 6))
        continue
    r = paired.query("metric=='nine' and comparison=='add_compressed_to_raw'").iloc[0]
    change = "$" + d(r.delta) + r"\,[" + d(r.low) + ", " + d(r.high) + "]$"
    a.append(
        line(
            [panel, f"{cols['n']:,}"]
            + [
                fmt(cols[n + "_nine"])
                for n in ("history", "compact_separate", "raw", "augmented_separate")
            ]
            + [change]
        )
    )
    c.append(
        line(
            [panel]
            + [
                fmt(cols[n + "_nine"])
                for n in (
                    "compact_value",
                    "compact_separate",
                    "augmented_value",
                    "augmented_separate",
                    "endpoint",
                    "nested",
                )
            ]
        )
    )
notes = {
    "lead": r"Exact compression preserves all the decisions of an issued ensemble. When we trained a model on compressed inputs and removed the original readings, capacity use fell on SENSE by 0.17 percentage points (95\% interval 0.05 to 0.31). Across eight tasks, three intervals lay below zero and five included zero.",
    "cross": r"On ENTSO-E the fitted model with both inputs gained 1.54 points over the ensemble. The gain over a model fitted to the trajectories alone was 0.90 points. All but one of the eight intervals for the added features include zero. On hourly Solar, capacity use fell by 4.43 points.",
    "outputnote": r"Compared with the original model that predicts each band separately, the smaller model gained 0.33 percentage points in Portugal (95\% interval 0.05 to 0.64) and lost 0.45 points on SENSE (0.24 to 0.71). Its smaller output does not consistently improve the decision.",
}
for k, v in dict(inputs="\n".join(a), top="\n".join(b), outputs="\n".join(c), **notes).items():
    s = s.replace("@" + k + "@", v)
(work / "evidence.tex").write_text(s)
for _ in range(2):
    with (work / "run.log").open("w") as f:
        subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-no-shell-escape",
                "evidence.tex",
            ],
            cwd=work,
            stdout=f,
            check=True,
        )
log = (work / "evidence.log").read_text()
for l in log.splitlines():
    if any(w in l for w in ["Warning", "Overfull", "Output written", "Missing character"]):
        print(l)
from pypdf import PdfReader

pdf = PdfReader(work / "evidence.pdf")
for i, page in enumerate(pdf.pages):
    t = page.extract_text()
    print(i + 1, len(t), t[-125:])
if not preview:
    assert len(pdf.pages) == 3 and "Overfull" not in log
    (C / "evidence.pdf").write_bytes((work / "evidence.pdf").read_bytes())
