"""Reproduce the two tables of reference forecasts, with completed histories only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N = HERE.parent
PAPER = N / "focused"
sys.path.insert(0, str(N / "analysis"))
from common import load_panel  # noqa: E402
from common_paper import D  # noqa: E402
from score import Panel, crps13, test_cases  # noqa: E402

s = pd.read_csv(N / "analysis/benchmark.csv")
members = s.loc[s.lead.eq(1), "model"].to_list()
summary = []
a, r = load_panel()
for lead in [2, 7, 14]:
    c = test_cases(lead)
    p = Panel(c, a, r)
    ref = None
    for m in ["large_c32768_none", *members[-6:-1]]:
        file = D / f"forecasts/d{lead:02d}" / (m + ".npy")
        if not file.exists():
            continue
        q = np.load(file, mmap_mode="r")
        assert q.shape == (len(c), 48, 13) and np.isfinite(q).all() and (q >= 0).all()
        v = q[p.mask].astype(float)
        assert np.all(np.diff(v, axis=1) >= -1e-6)
        loss = crps13(p.y, v)
        score = p.scaled(loss)
        if ref is None:
            ref = loss
            assert abs(score - s.loc[s.model.eq(m) & s.lead.eq(lead), "crps"].item()) < 1.0e-6
        else:
            summary.append(dict(lead=lead, model=m, crps=score, **p.paired(ref, loss)))
t = pd.DataFrame(summary)
print(t.round(4).to_string(index=False))
t.to_csv(HERE / "additional.csv", index=False)
complete = pd.concat([s, t]).set_index(["model", "lead"]).crps
i = -1
extra = []
out = []
for line in (N / "table1.tex").read_text().splitlines():
    if " & " in line and "Forecast &" not in line:
        i += 1
        m = members[i]
        cols = line.split(" & ")
        for j, h in enumerate([1, 2, 7, 14], 1):
            if (m, h) in complete.index:
                score = f"{complete[m, h]:.2f}"
                assert cols[j] in ["--", score]
                cols[j] = score
        line = " & ".join(cols)
        names = {
            0: "Latest reading",
            2: "Same weekday and half-hour",
            3: "Weighted mean over eight weeks",
            7: "Kernel density with holidays as Sundays",
            8: "LightGBM, recent readings",
            10: "LightGBM, 52 weeks and calendar",
            11: "LightGBM, refitted every 28 days",
            17: "Chronos-3 Large, meter readings alone",
        }
        if i in names:
            if i in [7, 8, 17]:
                out.append(r"\addlinespace[3pt]")
            out.append(" & ".join([names[i]] + cols[1:]))
    elif i == -1 or line.startswith((r"\bottomrule", r"\end{tabular")):
        if "multicolumn{7}" not in line:
            out.append(line)
    extra.append(line)
assert i == 17
(PAPER / "all_forecasts.tex").write_text("\n".join(extra) + "\n")
(PAPER / "table1.tex").write_text("\n".join(out) + "\n")
