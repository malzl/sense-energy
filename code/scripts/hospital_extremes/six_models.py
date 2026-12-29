"""Change in demand on the hottest and coldest days of the two extreme seasons with six models, LightGBM with the chosen settings.

    python six_models.py      writes scenarios/six_models.csv and the shares of resilient sites with the mean of six models
Same days, issues and intervals as rich_results.py; the published LightGBM is in the table for comparison.
"""

import numpy as np
import pandas as pd
from heterogeneity import outcomes, weights
from resilience import CLASSES, split
from response import frame, windows
from rich_results import get, interval
from rich_results import weights as fortnights
from run_rich import weather
from scenario_base import GROUPS, HOME, PRIVATE, panel

MODELS = ["regression", "lightgbm", "lightgbm_chosen", "timexer", "chronos2", "base", "large"]
SIX = [m for m in MODELS if m != "lightgbm"]


def main():
    a, w = panel(), fortnights()
    f = frame(a)
    g3 = a["service"][f["site"]]
    rows, sites = [], {}
    for name, months, level in (("s2026", (6, 7, 8), 0.95), ("w2010", (12, 1, 2), 0.05)):
        T1, inside = windows(a, weather(name)["temp"]), np.isin(f["month"], months)
        x = np.where(inside, T1, np.nan).transpose(1, 0, 2).reshape(77, -1)
        cut = np.nanquantile(x, level, axis=1)[None, :, None]
        keep = inside & (cut < T1 if level > 0.5 else cut > T1)
        for m in MODELS:
            v = get(a, m, name)["mean"] - get(a, m, "issued")["mean"]
            ok = keep & np.isfinite(v)
            n = ok.sum((0, 2))
            sites[m, name] = np.where(
                n > 0, np.where(ok, v, 0).sum((0, 2)) / np.maximum(n, 1), np.nan
            )
            for g in (-1, 0, 1, 2):
                k = ok & ((g3 == g) | (g < 0))
                rows.append(
                    (
                        name,
                        m,
                        "All sites" if g < 0 else GROUPS[g],
                        *interval(v, k, f["block"], w),
                        k.any((1, 2)).sum(),
                        np.unique(f["block"][k]).size,
                    )
                )
    t = pd.DataFrame(
        rows, columns=["scenario", "model", "group", "change", "lo", "hi", "n_issues", "fortnights"]
    )
    old = pd.read_csv(HOME / "rich_changes.csv").query(
        "days == 'extreme' and outcome == 'mean' and lead == 0 and issues == 'own' and group == 'All sites'"
    )
    for r in t[
        t.group.eq("All sites") & t.model.ne("lightgbm_chosen")
    ].itertuples():  # the stored results must come out again
        v = old[
            old.scenario.eq(r.scenario)
            & old.model.eq(r.model)
            & old.season.eq("summer" if r.scenario == "s2026" else "winter")
        ].change.iloc[0]
        assert abs(v - r.change) < 0.02, (r.model, r.scenario, v, r.change)
    trust = pd.factorize(a["trust"])[0]
    u, everyone = weights(trust.max() + 1), np.ones(77, bool)
    out, _ = outcomes(a)
    share = []
    for label, models in (
        ("six models, chosen LightGBM", SIX),
        ("six models, published LightGBM", [m for m in MODELS if m != "lightgbm_chosen"]),
        ("lightgbm_chosen", ["lightgbm_chosen"]),
    ):
        h, c = (np.nanmean([sites[m, n] for m in models], 0) for n in ("s2026", "w2010"))
        if "published" in label:
            print(
                "check against resilience.py",
                np.nanmax(np.abs(h - out["heat, six models"])),
                np.nanmax(np.abs(c - out["cold, six models"])),
            )
        for limit in (3, 5, 10):
            share += [
                (label, limit, q, *v)
                for q, v in zip(CLASSES, split(h, c, limit, everyone, trust, u), strict=True)
            ]
    s = pd.DataFrame(share, columns=["models", "limit", "class", "share", "lo", "hi", "sites"])
    t.to_csv(HOME / "six_models.csv", index=False, float_format="%.5g")
    s.to_csv(HOME / "six_models_classes.csv", index=False, float_format="%.5g")
    np.savez(PRIVATE / "six_models_sites.npz", **{f"{m}|{n}": v for (m, n), v in sites.items()})
    print(t.round(1).to_string())
    print(s[s.limit.eq(5)].round(1).to_string())


if __name__ == "__main__":
    main()
