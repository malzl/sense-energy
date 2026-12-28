"""Choose and store the two example forecasts of Fig. 4d.

Two acute hospitals, one reporting CHP units and one reporting none: in each group the site whose
increase in CRPS from day 1 to day 7 is closest to the group mean. One issue for both: a complete
week in which each site's weekly CRPS is as close as possible to its own median over all issues
(smallest larger distance in percentile rank). Writes private/examples.npz (no site identifiers).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CURRENT = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from cadence_scores import path_for  # noqa: E402
from grid import P, load  # noqa: E402
from stream import RAM  # noqa: E402

sys.path[:0] = [str(CURRENT / "fig4_peaks"), str(CURRENT / "fig5"), str(CURRENT)]
from fig4_peaks import generation  # noqa: E402

LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
a = load("main")
service, anchors = np.asarray(a["service"]), a["anchors"]
with np.load(CURRENT / "fig4_peaks/private/large.npz") as f:
    half = f["total"]
chp = generation(service, half)
day = half.sum(0).reshape(77, 7, 48, -1).sum(2)
day = 100 * day[..., 1] / day[..., 0]
increase = day[:, 6] - day[:, 0]
score, full = np.full((len(anchors), 77), np.nan), np.zeros((len(anchors), 77), bool)
for i, b in enumerate(anchors):
    with np.load(path_for("large", b, 0)) as f:
        c = f["crps"]
    full[i] = np.isfinite(c).all(1)
    n = np.isfinite(c).sum(1)
    score[i] = np.where(n > 0, np.nansum(c, 1) / np.maximum(n, 1), np.nan)
rank = pd.DataFrame(score).rank(pct=True).to_numpy()
sites = []
for state in ("Reported units", "Reported zero"):
    m = np.where((service == 0) & (chp == state))[0]
    j = m[np.abs(increase[m] - increase[m].mean()).argmin()]
    sites.append(j)
    print(
        state,
        len(m),
        "group mean",
        increase[m].mean().round(2),
        "chosen",
        increase[j].round(2),
        day[j].round(1),
    )
far = np.abs(rank[:, sites] - 0.5).max(1)
far[~full[:, sites].all(1)] = 9
i = int(far.argmin())
b = int(anchors[i])
issue = np.asarray(a["wall"][b]).astype("datetime64[ns]").astype("datetime64[m]")
at = [int(np.abs(P - v).argmin()) for v in LEVELS]
with np.load(RAM / "native/large" / str(b) / "00.npz") as f:
    q = 100 * f["q"][sites][:, :336][..., at] / a["scale"][sites][:, None, None]
y = 100 * a["y"][b : b + 336, sites].T / a["scale"][sites][:, None]
width = (q[..., 4] - q[..., 0]).reshape(2, 7, 48).mean(2)
inside = ((y >= q[..., 0]) & (y <= q[..., 4])).mean(1)
print(
    "issue",
    issue,
    "ranks",
    rank[i, sites].round(2),
    "holidays",
    int(a["holiday"][b : b + 336].sum()),
)
print(
    "width of the 80% interval, days 1 and 7:",
    width[:, [0, 6]].round(1).tolist(),
    "share inside",
    inside.round(2),
)
print(
    "largest change between half-hours:",
    np.abs(np.diff(y, axis=1)).max(1).round(0),
    "range",
    y.min(1).round(0),
    y.max(1).round(0),
)
np.savez(
    CURRENT / "fig4_peaks/private/examples.npz",
    q=q,
    y=y,
    levels=LEVELS,
    issue=str(issue),
    width=width,
)
