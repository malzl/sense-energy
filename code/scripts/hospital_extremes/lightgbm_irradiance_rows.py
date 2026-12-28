"""Supplementary Data 3 rows for LightGBM with the ensemble mean irradiance alone.

Same aggregation as hospital_rolling/paper_inputs.py. It first reproduces the earlier rows from the
backup, then prints the new ones. With --write it replaces the 44 cpu_solar rows line by line.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = str(Path(__file__).resolve().parents[3]) + "/"
sys.path.insert(0, R + "code/scripts/hospital_rolling")
from cadence_scores import path_for  # noqa: E402
from grid import load  # noqa: E402

a = load("main")
bs = a["anchors"]
ids = (bs - bs[0]) // (48 * 14)
B = ids.max() + 1
D = "/dev/shm/sense-extremes-1018/lightgbm_irradiance/"
W = np.random.default_rng(20261221).exponential(size=(3999, B))
LEADS = [f"day_{k}" for k in range(1, 8)] + [
    "week",
    "day_1_weekday",
    "day_1_weekend",
    "day_1_bank_holiday",
]


def tab(get):
    x = np.zeros((B, 77, 11, 5))
    end = a["split"][-1]
    for b, g in zip(bs, ids, strict=False):
        with np.load(get(b)) as f:
            c, r, w, k = (
                f["crps"].astype(float),
                f["residual"].astype(float),
                f["width80"].astype(float),
                f["covered"],
            )
        m = np.isfinite(c)
        s = np.stack(
            [m, np.nan_to_num(c), np.nan_to_num(abs(r)), ((k & 2) != 0) & m, np.nan_to_num(w)], -1
        )
        x[g, :, :7] += s.reshape(77, 7, 48, 5).sum(2)
        t = (b + np.arange(48)).clip(max=end - 1)
        dt = np.where(a["holiday"][t], 2, (a["weekday"][t] >= 5).astype(int))
        for i in np.unique(dt):
            x[g, :, 8 + i] += s[:, :48][:, dt == i].sum(1)
    x[:, :, 7] = x[:, :, :7].sum(2)
    return x


def rows(ref, new, like):
    out = []
    groups = {
        "All": np.ones(77, bool),
        "Acute": a["service"] == 0,
        "Other inpatient": a["service"] == 1,
        "Other clinical": a["service"] == 2,
    }
    for i, l in enumerate(LEADS):  # noqa: E741
        n = ref[:, :, i, 0]
        assert (n == new[:, :, i, 0]).all()
        used = n.sum(0) > 0
        for g, m in groups.items():
            u = used & m

            def s(x, k):
                return 100 * x[:, u, i, k].sum(0) / n[:, u].sum(0)  # noqa: B023

            def bo(x):
                return (100 * (W @ x[:, u, i, 1]) / (W @ n[:, u])).mean(1)  # noqa: B023

            v0, v1, b0, b1 = s(ref, 1), s(new, 1), bo(ref), bo(new)

            def q(z):
                return np.quantile(z, [0.025, 0.975])

            r = dict(like.loc[(l, g)])
            r.update(
                lead_window=l,
                service=g,
                sites=int(u.sum()),
                forecasts=int(n[:, u].sum()),
                blocks=int((n[:, u].sum(1) > 0).sum()),
                sites_improved=int((v1 < v0).sum()),
                sites_tied=int((v1 == v0).sum()),
                reference_crps_pct=v0.mean(),
                crps_pct=v1.mean(),
                difference_pp=(v1 - v0).mean(),
            )
            for nm, z in [("reference_crps", b0), ("crps", b1), ("difference", b1 - b0)]:
                r[nm + "_lo95"], r[nm + "_hi95"] = q(z) if r["blocks"] >= 8 else (np.nan, np.nan)
            if i < 8:
                for p, x in [("reference_", ref), ("", new)]:
                    for k, nm in [(2, "mae_pct"), (3, "coverage80_pct"), (4, "width80_pct")]:
                        r[p + nm] = s(x, k).mean()
            out.append(r)
    return pd.DataFrame(out)


PROFILES = R + "results/experiments/clinical_review/profiles/"
C = pd.read_csv(
    PROFILES + "figure_agent/current/backup_before_same_matrix/supplementary_data_3.csv"
)
old = C[(C.reference == "cpu_control") & (C.run == "cpu_solar")]
like = old.set_index(["lead_window", "service"], drop=False)
ref = tab(lambda b: path_for("cpu_control", b, 0))
chk = rows(ref, tab(lambda b: path_for("cpu_solar", b, 0)), like)[C.columns].set_index(
    ["lead_window", "service"]
)
o = old.set_index(["lead_window", "service"])
num = o.select_dtypes("number").columns
dif = np.nanmax(
    abs(chk.loc[o.index, num].astype(float).to_numpy() - o[num].astype(float).to_numpy())
)
print("largest difference from published rows", dif)
assert (chk.loc[o.index, num].isna().to_numpy() == o[num].isna().to_numpy()).all() and dif < 2e-4
new = rows(ref, tab(lambda b: D + f"{b}.npz"), like)[C.columns]
new["change"] = "Solar irradiance"
w = new[(new.lead_window == "week")]
print(
    w[
        [
            "service",
            "reference_crps_pct",
            "crps_pct",
            "difference_pp",
            "difference_lo95",
            "difference_hi95",
            "sites_improved",
            "sites",
        ]
    ]
    .round(4)
    .to_string()
)
print(
    old[old.lead_window == "week"][
        [
            "service",
            "crps_pct",
            "difference_pp",
            "difference_lo95",
            "difference_hi95",
            "sites_improved",
        ]
    ]
    .round(4)
    .to_string()
)

path = Path(PROFILES + "revision/supplementary_data_3.csv")
fresh = {
    tuple(f.split(",")[5:7]): f + "\n"
    for f in new.to_csv(index=False, float_format="%.8g").splitlines()[1:]
}
lines = path.read_text().splitlines(keepends=True)
hit = [k for k, l in enumerate(lines) if l.split(",")[2:4] == ["cpu_control", "cpu_solar"]]  # noqa: E741
assert len(hit) == 44
after = list(lines)
for k in hit:
    after[k] = fresh[tuple(lines[k].split(",")[5:7])]
print("rows already current" if after == lines else "rows differ")
if "--write" in sys.argv:
    path.write_text("".join(after))
