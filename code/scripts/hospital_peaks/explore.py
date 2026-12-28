"""First look at the upper-quantile scores: by model, service group, site and lead."""

import numpy as np
from scipy.stats import spearmanr
from weighted import NAMES, PRIVATE, load

a = load("main")
group = {"all": np.ones(77, bool)} | {
    g: a["service"] == k for k, g in enumerate(["acute", "inpatient", "clinical"])
}
keys = ["cpu_lastweek", "cpu_ewma", "cpu_uni", "c2", "base", "large"]
x = {}
for k in keys:
    with np.load(PRIVATE / f"{k}.npz") as f:
        x[k] = f["total"]
i = {n: s for s, n in enumerate(NAMES)}


def site(k, name, lead=slice(None)):
    t = x[k][:, :, lead].sum((0, 2))
    return 100 * t[:, i[name]] / t[:, 0]


day = [slice(48 * d, 48 * d + 48) for d in range(7)]
print("method, group: weekly crps, upper, lower, loss95, loss99, share below q90; upper d1..d7")
for g, m in group.items():
    for k in keys:
        w = [site(k, n)[m].mean() for n in NAMES[1:4] + NAMES[5:7] + ["cover90"]]
        d = [site(k, "upper", s)[m].mean() for s in day]
        print(f"{g:9} {k:13}", np.round(w, 2), np.round(d, 2))
print(
    "\nrelative gain of Chronos-3 Large over LightGBM and Chronos-2, %, by day: crps | upper | loss99"
)
for ref in ["cpu_uni", "c2", "cpu_ewma"]:
    for g, m in group.items():
        r = [
            [100 * (1 - site("large", n, s)[m].mean() / site(ref, n, s)[m].mean()) for s in day]
            for n in ["crps", "upper", "loss99"]
        ]
        print(f"{ref:9}{g:9}", " | ".join(str(np.round(v, 0).astype(int)) for v in r))
print("\nsites where Large beats LightGBM by day: crps, upper, loss95, loss99")
for n in ["crps", "upper", "loss95", "loss99"]:
    print(n, [int((site("large", n, s) < site("cpu_uni", n, s)).sum()) for s in day])
print("\nupper share of upper+lower loss, Chronos-3 Large, site quantiles by day")
for s in day:
    r = site("large", "upper", s) / (site("large", "upper", s) + site("large", "lower", s))
    print(
        np.round(np.quantile(100 * r, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]), 1), int((r > 0.5).sum())
    )
print("\nspread over sites of upper score, Large, day 1 and 7", *[np.round(np.quantile(site("large", "upper", day[d]), [0, .1, .25, .5, .75, .9, 1]), 2) for d in (0, 6)])  # fmt: skip
up1, up7 = site("large", "upper", day[0]), site("large", "upper", day[6])
print(
    "rank corr of crps and upper, week", spearmanr(site("large", "crps"), site("large", "upper"))[0]
)
growth = up7 / up1
print("growth day7/day1 of upper by group", {g: np.round(np.quantile(growth[m], [.1, .5, .9]), 2) for g, m in group.items()})  # fmt: skip
print(
    "chp growth",
    {int(c): round(float(np.median(growth[a["chp"] == c])), 2) for c in np.unique(a["chp"])},
)
lead = 100 * (x["large"].sum(0)[..., i["upper"]] / x["large"].sum(0)[..., 0])
un = 100 * (x["cpu_uni"].sum(0)[..., i["upper"]] / x["cpu_uni"].sum(0)[..., 0])
print(
    "upper by lead hour (3 h means), all sites, Large",
    np.round(lead.mean(0).reshape(-1, 6).mean(1)[:16], 2),
)
print("same LightGBM", np.round(un.mean(0).reshape(-1, 6).mean(1)[:16], 2))
