"""Forecasts with all five weather variables for hospitals that the model has not seen: one trust left out at a time.

CRPS (issued weather, days 1 to 7) and change in demand on the hottest and coldest 5% of days, for LightGBM and TimeXer with all hospitals
and with the trust of each hospital left out. Differences are paired (left out minus all) on the same issues, sites and days; intervals:
exponential weights on fortnights of issues. The Chronos models have never seen readings of these hospitals.

    python unseen_rich.py        writes unseen_rich.csv
"""

import numpy as np
import pandas as pd
from outside_range import weights
from response import frame, windows
from rich_results import FEWEST, get, interval
from run_rich import weather
from scenario_base import GROUPS, HOME, panel

PAIRS = {"LightGBM": ("lightgbm_all", "lightgbm_trust"), "TimeXer": ("timexer", "timexer_trust")}
EVENTS = {"s2022": ((6, 7, 8), 0.95), "s2026": ((6, 7, 8), 0.95), "w2010": ((12, 1, 2), 0.05)}


def main():
    a, w = panel(), weights()
    f, g3 = frame(a), np.asarray(a["service"])[frame(a)["site"]]
    rows = []

    def add(what, model, group, lead, x, y, ok):
        for name, v in (("all hospitals", x), ("trust left out", y), ("difference", y - x)):
            rows.append(
                (
                    what,
                    model,
                    group,
                    lead,
                    name,
                    *interval(v, ok, f["block"], w),
                    int(ok.sum()),
                    int(np.unique(f["block"][ok]).size),
                )
            )

    for model, keys in PAIRS.items():
        base = [get(a, k, "issued") for k in keys]
        if any(b is None or np.isfinite(b["crps"]).any((1, 2)).sum() < 399 for b in base):
            print("waiting for", model)
            continue
        for g in (-1, 0, 1, 2):
            group = "All sites" if g < 0 else GROUPS[g]
            for lead in range(8):
                ok = (
                    np.isfinite(base[0]["crps"])
                    & np.isfinite(base[1]["crps"])
                    & ((g3 == g) | (g < 0))
                    & ((f["lead"] == lead - 1) | (lead == 0))
                )
                add("crps", model, group, lead, base[0]["crps"], base[1]["crps"], ok)
        for event, (months, p) in EVENTS.items():
            z = [get(a, k, event) for k in keys]
            if any(v is None for v in z):
                continue
            T = np.where(np.isin(f["month"], months), windows(a, weather(event)["temp"]), np.nan)
            cut = np.nanquantile(T.transpose(1, 0, 2).reshape(77, -1), p, axis=1)[None, :, None]
            hit = cut < T if p > 0.5 else cut > T
            for g in (-1, 0, 1, 2):
                d = [v["mean"] - b["mean"] for v, b in zip(z, base, strict=False)]
                ok = hit & np.isfinite(d[0]) & np.isfinite(d[1]) & ((g3 == g) | (g < 0))
                add(event, model, "All sites" if g < 0 else GROUPS[g], 0, *d, ok)
    t = pd.DataFrame(
        rows,
        columns=[
            "what",
            "model",
            "group",
            "lead",
            "version",
            "value",
            "lo",
            "hi",
            "site_days",
            "fortnights",
        ],
    )
    t.to_csv(HOME / "unseen_rich.csv", index=False)
    s = t[t.lead.eq(0)].assign(
        v=lambda d: [
            f"{x:.2f} [{lo:.2f}, {h:.2f}]" for x, lo, h in zip(d.value, d.lo, d.hi, strict=False)
        ]
    )
    pd.set_option("display.width", 220)
    print(s.pivot(index=["what", "group"], columns=["model", "version"], values="v").to_string())
    print("intervals need", FEWEST, "fortnights")


if __name__ == "__main__":
    main()
