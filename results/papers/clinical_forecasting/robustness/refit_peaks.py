"""Repeat the archived peak computations after substituting 28-day tree refits in memory."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import compute  # noqa: E402
import peaks  # noqa: E402

dest = HERE / "refit_peaks"
(dest / "analysis").mkdir(parents=True, exist_ok=True)
peaks.OUT = dest
peaks.models = {
    name: (model + "_refit" if name.startswith("trees") else model)
    for name, model in peaks.models.items()
}
peaks.main()
site = pd.read_csv(dest / "analysis/site_peaks.csv")
assert (site.site_days == 21240).all()
assert (
    abs(site.query("model=='temperature' and method=='historical'").crps.item() - 13.33378044)
    < 1e-6
)
compute.H.MODELS = {
    key: (value + "_refit" if key[0] == "tree" else value)
    for key, value in compute.H.MODELS.items()
}
data, diversity, ns, info = compute.collect()
assert info["scored"] == 1924
summary = compute.bootstrap(np.isfinite(diversity))


def slot(model, arm):
    return data[(model, arm, "empirical")][:, :, 1, 0]


pred = slot("tree", "temperature")
issued = slot("chronos", "temperature")
assert abs(summary(issued)["estimate"] - 11.5697) < 0.001
rows = []
for arm in ["flag", "climatology", "temperature"]:
    v = slot("tree", arm)
    cov = data[("tree", arm, "empirical")][:, :, 1, 1]
    rows.append(
        dict(
            arm=arm,
            score=summary(v)["estimate"],
            coverage=summary(cov)["estimate"],
            **summary(pred - v),
        )
    )
rows.append(
    dict(
        arm="chronos_daily_minus_refit_daily",
        score=summary(issued)["estimate"],
        coverage=summary(data[("chronos", "temperature", "empirical")][:, :, 1, 1])["estimate"],
        **summary(issued - pred),
    )
)
out = pd.DataFrame(rows)
out.to_csv(dest / "coincident.csv", index=False)
print(out.round(4).to_string(index=False))
