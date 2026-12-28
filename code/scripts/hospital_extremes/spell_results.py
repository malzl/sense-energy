"""Does demand grow with the length of a hot or cold spell, and do warm nights or sunshine add to it? Forecasts for the spells of spells.py.

Change = median forecast with the spell minus median forecast with normal weather, same model, issue and site, % of mean demand.
Days are calendar days after the issue (day 7 ends at 16:30). Contrasts on the same day use the same weather on that day.

    python spell_results.py          writes spell_days.csv, spell_contrasts.csv and spell_paths.csv (groups only)
"""

import numpy as np
import pandas as pd
from response import frame
from rich_results import interval, weights
from scenario_base import HOME, RAM, four, panel

MODELS = ["regression", "lightgbm", "timexer", "chronos2", "base", "large"]
HOT = ["hot1", "hot3", "hot5", "hot5cool", "hot5warm", "hot5bright", "hot5dull"]
COLD = ["cold1", "cold3", "cold5"]
START = 15  # half-hours from 16:30 to midnight
CONTRASTS = {  # name: (first, second, days)
    "three days minus one, day 5": ("hot3", "hot1", [5]), "five days minus one, day 5": ("hot5", "hot1", [5]), "warm minus cool nights, days 2-5": ("hot5warm", "hot5cool", [2, 3, 4, 5]),
    "bright minus dull, days 1-5": ("hot5bright", "hot5dull", [1, 2, 3, 4, 5]), "one hot day, day 5": ("hot1", None, [5]), "five hot days, day 5": ("hot5", None, [5]),
    "first day after one hot day": ("hot1", None, [6]), "first day after five hot days": ("hot5", None, [6]), "second day after five hot days": ("hot5", None, [7]),
    "cold: three days minus one, day 5": ("cold3", "cold1", [5]), "cold: five days minus one, day 5": ("cold5", "cold1", [5]), "one cold day, day 5": ("cold1", None, [5]), "five cold days, day 5": ("cold5", None, [5]),
    "first day after five cold days": ("cold5", None, [6]), "second day after five cold days": ("cold5", None, [7]),
}  # fmt: skip


def load(a, model, name):
    """Median path [issue, site, half-hour]; NaN where an issue was not run."""
    out = np.full((len(a["anchors"]), 77, 336), np.nan, "f")
    at = {int(b): i for i, b in enumerate(a["anchors"])}
    for f in (RAM / "runs" / f"{model}_rich" / f"spell_{name}").glob("*[0-9].npz"):
        with np.load(f) as z:
            out[at[int(f.stem)]] = 100 * z["q"][:, :, 1]
    return out if np.isfinite(out).any() else None


def days(x):
    """Mean over calendar days 1 to 7 after the issue."""
    return np.stack([x[:, :, START + 48 * k : START + 48 * (k + 1)].mean(-1) for k in range(7)], -1)


def main():
    a, w = panel(), weights()
    f, grp, scale = frame(a), four(a), np.asarray(a["scale"], float)
    groups = {
        "All sites": (grp >= 0, 1),
        "All sites, demand-weighted": (grp >= 0, scale),
        "Without acute CHP": (grp != 1, 1),
        "Acute": (grp < 2, 1),
        "Other inpatient": (grp == 2, 1),
        "Other clinical": (grp == 3, 1),
    }
    rows, con, paths = [], [], []
    for m in MODELS:
        got = {n: load(a, m, n) for n in ("normal", *HOT, "wnormal", *COLD)}
        for spells, base in ((HOT, "normal"), (COLD, "wnormal")):
            if got[base] is None:
                continue
            d = {n: got[n] - got[base] for n in spells if got[n] is not None}
            day = {n: days(v) for n, v in d.items()}
            for g, (k, u) in groups.items():
                c = np.broadcast_to(u, 77)[None, :, None] / np.mean(np.broadcast_to(u, 77)[k])
                for n, v in day.items():
                    ok = np.isfinite(v) & k[None, :, None]
                    for t in range(7):
                        one = ok & (np.arange(7) == t)
                        rows.append(
                            (
                                m,
                                g,
                                n,
                                t + 1,
                                *interval(np.nan_to_num(v) * c, one, f["block"], w),
                                int(one.any((1, 2)).sum()),
                            )
                        )
                    with np.errstate(invalid="ignore"):
                        p = np.nanmean((d[n] * c)[:, k], (0, 1))
                    paths += [(m, g, n, h, p[h]) for h in range(336)]
                for name, (x, y, at) in CONTRASTS.items():
                    if x not in day or (y and y not in day):
                        continue
                    v = day[x] - (day[y] if y else 0)
                    ok = np.isfinite(v) & k[None, :, None] & np.isin(np.arange(7) + 1, at)
                    con.append(
                        (
                            name,
                            m,
                            g,
                            *interval(np.nan_to_num(v) * c, ok, f["block"], w),
                            int(ok.any((1, 2)).sum()),
                        )
                    )
    for name, r, c in (
        ("spell_days", rows, "model group spell day change lo hi issues"),
        ("spell_contrasts", con, "contrast model group change lo hi issues"),
        ("spell_paths", paths, "model group spell halfhour change"),
    ):
        t = pd.DataFrame(r, columns=c.split())
        t.to_csv(HOME / f"{name}.csv", index=False)
        if name == "spell_contrasts":
            pd.set_option("display.width", 240)
            s = t[t.group.isin(["All sites", "Acute"])]
            s = s.assign(
                v=[
                    f"{x:.1f} [{lo:.1f},{h:.1f}]"
                    for x, lo, h in zip(s.change, s.lo, s.hi, strict=False)
                ]
            )
            print(
                s.pivot(index=["group", "contrast"], columns="model", values="v")
                .reindex(CONTRASTS, level=1)
                .to_string()
            )


if __name__ == "__main__":
    main()
