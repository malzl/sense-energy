"""Recompute CRPS from forecast quantiles and original observations in the archived case order."""

import _fig2 as F
import numpy as np
import pandas as pd
from common import load_panel
from common_paper import OUT, D
from fig2_scores import site_paired
from score import Panel, crps13, test_cases

index = F.site_index().set_index("j")
root = OUT / "analysis"
s = F.summary()
a, r = load_panel()
sites, pairs, comparison, table = [], [], [], []
ref = "large_c32768_none"
other = "lgb_long_refit"


def loss(panel, arr):
    return crps13(panel.y, arr[panel.mask].astype("float64"))


def summary(lead):
    cases = test_cases(lead)
    panel = Panel(cases, a, r)
    base = D / f"forecasts/d{lead:02d}"
    members = s[s.lead.eq(lead)].model.to_list()
    errors = {}
    for m in members:
        q = np.load(base / (m + ".npy"), mmap_mode="r")
        assert len(q) == len(cases)
        v = loss(panel, q)
        scale = panel.scaled(v)
        errors[m] = v
        assert abs(scale - s[s.lead.eq(lead) & s.model.eq(m)].crps.item()) < 1e-6
        site = panel.site_means(v / panel.scale) * 100
        if lead == 1:
            sites.extend(
                dict(lead=lead, model=m, site=int(index.site.iloc[j]), crps=val)
                for j, val in enumerate(site)
            )
        table.append(
            dict(
                lead=lead,
                model=m,
                crps=scale,
                mean_kwh=v.mean(),
                n=len(v),
                acute=site[r.acute].mean(),
                other=site[~r.acute].mean(),
            )
        )
    for rival in [other, "lgb_long", "kde_holiday", "large_c672_none", "base_c32768_none"]:
        if rival not in errors:
            continue
        pairs.append(
            dict(lead=lead, model=ref, rival=rival, **panel.paired(errors[ref], errors[rival]))
        )
    if lead == 1:
        est, lo, hi, _, _ = site_paired(panel, errors[ref], errors["lgb_long"], 3999)
        pd.DataFrame(
            dict(lead=1, site=index.site, group=index.group, change=est, lo=lo, hi=hi)
        ).to_csv(root / "site_pairs.csv", index=False)
        screen = pd.read_csv(D / "sensitivity/eric_screen.csv").set_index("j")
        assert screen.flag.eq("ok").sum() == 48
        for label, mask in [("acute", r.acute), ("ERIC", screen.flag.eq("ok"))]:
            p = Panel(cases, a, r, extra_mask=mask.to_numpy()[cases.j, None])
            va, vb = [loss(p, np.load(base / (m + ".npy"), mmap_mode="r")) for m in (ref, other)]
            comparison.append(
                dict(sample=label, crps_a=p.scaled(va), crps_b=p.scaled(vb), **p.paired(va, vb))
            )
        p = Panel(cases, a, r, zeros=True)
        va, vb = [loss(p, np.load(base / (m + ".npy"), mmap_mode="r")) for m in (ref, other)]
        comparison.append(
            dict(sample="zeros", crps_a=p.scaled(va), crps_b=p.scaled(vb), **p.paired(va, vb))
        )
    print(lead, len(members), len(panel.y), flush=True)


for lead in [1, 2, 7, 14]:
    summary(lead)
means = pd.DataFrame(sites)
print(means.pivot(index="site", columns="model", values="crps").idxmin(axis=1).value_counts())
for name, data in [
    ("sites", sites),
    ("pairs", pairs),
    ("sample", comparison),
    ("benchmark", table),
]:
    frame = pd.DataFrame(data)
    frame.to_csv(root / f"{name}.csv", index=False, float_format="%.9f")
    if name in ["pairs", "sample"]:
        print(frame.round(4).to_string(index=False))
