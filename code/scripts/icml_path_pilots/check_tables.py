"""Cross-check each entry in the four result tables against saved summaries."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from panel import RESULT

src = Path(__file__).parent
root = RESULT / "summary"
for f in src.glob("*.md"):
    for url in re.findall(r"\]\(([^)]+)\)", f.read_text()):
        if not url.startswith(("http", "#")):
            assert (src / url).exists(), (f, url)
data = (src / "RESULTS.md").read_text()
t = {}
for line in data.splitlines():
    if not line.startswith("|"):
        continue
    row = [c.strip() for c in line.split("|")[1:-1]]
    if row[0].startswith("Table "):
        i = int(row[0][6])
        t[i] = []
    elif not row[0].startswith("---"):
        t[i].append(
            [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", " ".join(row[1:]).replace("−", "-"))]
        )
base = "base.recon_increment"
d = pd.read_csv(root / "sense_full.csv", index_col=0)
refs = [
    "shuffle",
    "asktwice_rank",
    "implied_ar",
    "daily_extrema",
    "pathfm",
    "recon",
    "recon_increment",
    "recon_learned",
]
np.testing.assert_allclose(
    np.array(t[4])[:, :5],
    d.loc[["base." + r for r in refs], ["step", "peak", "ramp", "duration", "time"]].to_numpy(),
    atol=0.000501,
)
np.testing.assert_allclose(
    np.array(t[4])[:, 5], d.loc[["base." + r for r in refs], "capture"].to_numpy(), atol=0.00501
)
d = pd.read_csv(root / "public_paired.csv").set_index(["method", "ref", "metric"])
for row, k in zip(
    t[2],
    [
        "base.baron",
        "base.asktwice",
        "base.asktwice_rank",
        "base.implied_ar",
        "base.pathfm",
        "timestral.asktwice_rank",
        "base.recon",
    ],
    strict=True,
):
    z = d.loc[(base, k, "six")]
    np.testing.assert_allclose(
        row, [z.gain, z.lo, z.hi, z.wins, 31, d.loc[(base, k, "three")].gain], atol=0.00501
    )
for row, mod in zip(t[3], ["chronos2", "timestral"], strict=True):
    ref = mod + ".asktwice_rank"
    z = d.loc[(mod + ".reordered", ref, "six")]
    np.testing.assert_allclose(
        row, [d.loc[(mod + ".recon_increment", ref, "six")].gain, z.gain, z.lo, z.hi], atol=0.00501
    )
c = pd.read_csv(root / "sensitivity.csv")
e = pd.read_csv(root / "sense_full_paired.csv")
for row, key in zip(
    t[1], ["original", "minute_pilot", "minute_followup", "sense_full"], strict=True
):
    if key == "sense_full":
        g = e[(e.method == base) & (e.metric == "ramp")]
        k = "base."
    else:
        g = c[(c.method == "recon_increment") & (c.metric == "ramp") & (c["sample"] == key)]
        k = ""
    np.testing.assert_allclose(
        row,
        g.set_index("ref").loc[[k + r for r in ["recon", "pathfm", "direct_native"]], "gain"],
        atol=0.00501,
    )
print("Verified all four tables and relative links")
