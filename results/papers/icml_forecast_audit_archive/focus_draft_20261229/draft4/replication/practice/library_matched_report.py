"""Study P (PROTOCOL.md): which candidate each stored default search would choose with one validation objective.

    nf/bin/python -B library_matched_report.py

For each of the 60 searches the ten candidates of library_matched.py are compared three times on the same 28 validation
days: (i) by the loss that the library compares, at the spacing of each candidate, (ii) by the error of the forecasts
issued at every hour, (iii) by the error of the forecasts issued at midnight and at noon, with equal weight. Errors of the
three choices on later days are compared with the weights of practice/report.py (series, 14-day periods and searches).
Writes tables/library_matched.csv (one row per search), tables/library_matched_summary.csv (one per network and dataset)
and tables/library_matched_candidates.csv (the losses of all 600 fits).
"""

import json

import library_example as L
import numpy as np
import pandas as pd
import report as r
from library_matched import CASES, OUT

TABLES = L.OUT.parent / "tables"
RULES = {"library": "own", "every_hour": "every", "midnight_noon": "both"}


def candidates():
    rows = [json.loads(p.read_text()) for n, d in CASES for p in sorted((OUT / f"{n.lower()}_{d}").glob("candidate_*.json"))]
    d = pd.DataFrame(rows)
    assert len(d) == 600 and not d.duplicated(["network", "data", "seed", "trial"]).any() and d.spacing.isin((1, 24)).all()
    return d.assign(both=(d.midnight + d.noon) / 2)


def later(network, data, seed, trial):
    with np.load(OUT / f"{network.lower()}_{data}" / f"candidate_{seed}_{trial}.npz") as f:
        return pd.DataFrame(f["later"], index=pd.MultiIndex.from_arrays(f["later_key"].T, names=["zone", "segment", "day"]), columns=["midnight", "noon"])


def main():
    d = candidates()
    print("candidates with a loss that is not finite:", int((~d.finite).sum()))
    print("largest relative difference between the stored loss of the search and the loss of the new fit:", f"{(d.own / d.searched - 1).abs().max():.1e}",
          "| candidates beyond 0.1%:", int(((d.own / d.searched - 1).abs() > 1e-3).sum()))
    d.drop(columns=["finite", "minutes"]).to_csv(TABLES / "library_matched_candidates.csv", index=False, float_format="%.8g")
    rows, summary = [], []
    for (network, data), case in d.groupby(["network", "data"], sort=False):
        parts = []
        for seed, c in case.groupby("seed"):
            c = c.set_index("trial")
            row = dict(network=network, data=data, seed=seed, hourly_candidates=int((c.spacing == 1).sum()), stored=int(c.index[c.chosen][0]))
            frames = []
            for rule, col in RULES.items():
                t = int(c[col].idxmin())
                row |= {rule: t, f"{rule}_spacing": int(c.spacing[t]), f"{rule}_later_midnight": c.later_midnight[t], f"{rule}_later_noon": c.later_noon[t]}
                frames.append(later(network, data, seed, t).add_prefix(rule + "_"))
            for col in ("every", "both"):  # the best hourly against the best daily candidate under a common objective
                best = c.groupby("spacing")[col].min()
                row[f"{col}_hourly_over_daily"] = best.get(1, np.nan) / best.get(24, np.nan)
            rows.append(row)
            q = pd.concat(frames, axis=1, join="inner")
            parts.append((q.to_numpy(), q.index.get_level_values("zone").to_numpy(), q.index.get_level_values("day").to_numpy()))
        z = pd.DataFrame(r.draws(parts, None), columns=q.columns)
        s = pd.DataFrame(rows[-len(parts):])
        out = dict(network=network, data=data, searches=len(s), with_both_spacings=int(s.hourly_candidates.between(1, 9).sum()),
                   same_candidate=int((s.library == s.stored).sum()))
        for rule in RULES:
            out[f"{rule}_hourly"] = int((s[f"{rule}_spacing"] == 1).sum())
        for rule in ("every_hour", "midnight_noon"):
            for hour in ("midnight", "noon"):
                gain = r.cut(z[f"library_{hour}"], z[f"{rule}_{hour}"])  # positive: lower error than the choice of the library
                out |= dict(zip([f"{rule}_{hour}{e}" for e in ("", "_lo", "_hi")], r.band(gain.to_numpy(), len(parts))[:3], strict=True))
        summary.append(out)
    per, summary = pd.DataFrame(rows), pd.DataFrame(summary)
    per.to_csv(TABLES / "library_matched.csv", index=False, float_format="%.6g")
    summary.to_csv(TABLES / "library_matched_summary.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print(summary.iloc[:, :8].to_string(index=False))
    print(summary[["network", "data", *[c for c in summary.columns if c.startswith(("every_hour_m", "every_hour_n"))]]].round(2).to_string(index=False))
    print(summary[["network", "data", *[c for c in summary.columns if c.startswith("midnight_noon_") and not c.endswith("hourly")]]].round(2).to_string(index=False))
    n = len(per)
    print(f"\nP1 same candidate {int((per.library == per.stored).sum())} of {n}, daily windows {int((per.library_spacing == 24).sum())}")
    ok = (summary.every_hour_hourly >= 8).sum()
    print(f"P2 every hour: hourly windows in {int((per.every_hour_spacing == 1).sum())} of {n}; at least eight of ten in {ok} of 6 combinations")
    print(f"P3 midnight and noon: hourly windows in {int((per.midnight_noon_spacing == 1).sum())} of {n}")
    print(f"P4 every hour against the library on later days: lower error at noon (interval above zero) in {int((summary.every_hour_noon_lo > 0).sum())} of 6,"
          f" higher error at midnight (interval below zero) in {int((summary.every_hour_midnight_hi < 0).sum())} of 6")
    print(f"searches whose ten candidates include both spacings: {int(per.hourly_candidates.between(1, 9).sum())} of {n};"
          f" candidates with hourly windows: {int((d.spacing == 1).sum())} of {len(d)}")
    both = per[per.hourly_candidates.between(1, 9)]
    for col in ("every", "both"):
        v = both[f"{col}_hourly_over_daily"]
        print(f"best hourly over best daily candidate, objective {col}: median {v.median():.3f}, below one in {int((v < 1).sum())} of {len(v)}")


if __name__ == "__main__":
    main()
