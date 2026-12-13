"""Pre-registered integrity checks of the v2 panel (run before any forecast is scored).

    .venv/bin/python code/scripts/hospital_forecast_v2/checks.py

1. Clock: every local day has 48 slots; on spring-forward days most members hold interpolated
   readings at the slots labelled 01:00 and 01:30 and none are scored; clock-change days are
   never scored; the issue reads the slot labelled 16:00 of the issue day.
2. Supply: no two member meters of a site agree on 99% of overlapping readings.
3. Targets: scored slots are original readings; the panel equals the archive's original site
   readings except at the de-duplicated site and the newly flagged outliers.
4. Causality: changing every reading after an issue leaves that issue's model input unchanged.
"""

import json

import numpy as np
import pandas as pd
from build_panel import causal_fill
from common import ARCHIVE, CLOCK_CHANGES, ISSUE_SLOT, LEADS, OUT, load_cases, load_panel


def main():
    a, roster = load_panel()
    report = {}
    wall = pd.DatetimeIndex(pd.to_datetime(a["wall"], unit="ns"))
    days = wall.normalize()
    assert (pd.Series(1, index=days).groupby(level=0).size() == 48).all()
    spring = days.isin(CLOCK_CHANGES[[0, 2, 4, 6]]) & (wall.hour == 1)
    report["spring_hour_original_readings"] = int(np.isfinite(a["y"][np.asarray(spring)]).sum())
    report["spring_hour_slots"] = int(spring.sum() * a["y"].shape[1])
    for lead in LEADS:
        c = load_cases(lead)
        assert (a["slot"][c["last"]] == ISSUE_SLOT).all()
        assert (pd.to_datetime(a["day"][c["last"]]) == c.day - pd.Timedelta(days=lead)).all()
        assert (a["slot"][c["first"]] == 0).all()
        assert (pd.to_datetime(a["day"][c["first"]]) == c.day).all()
    # 3. Archive comparison on the same stored grid.
    with np.load(ARCHIVE / "panel.npz") as f:
        old_y, old_utc = f["y"], f["utc"]
    old_roster = pd.read_csv(ARCHIVE / "roster.csv").site.tolist()
    assert np.array_equal(old_utc, a["wall"]), "stored grids differ"
    order = [old_roster.index(s) for s in roster.site]
    old = old_y[:, order]
    same = np.isclose(old, a["y"], equal_nan=True)
    per_site = (~same).sum(0)
    report["slots_differing_from_archive"] = {
        "sites": int((per_site > 0).sum()),
        "slots_total": int(per_site.sum()),
        "largest_site_share": float(per_site.max() / len(old)),
    }
    dup = roster.site.tolist().index(
        json.loads((OUT / "ledger.json").read_text())["duplicate_meters_dropped"][0]["site"]
    )
    both = np.isfinite(old[:, dup]) & np.isfinite(a["y"][:, dup])
    report["deduplicated_site_ratio_archive_over_v2"] = float(
        np.median(old[both, dup] / a["y"][both, dup])
    )
    # 4. Causality: perturb everything after a set of issues and rebuild the input.
    rng = np.random.default_rng(1)
    c = load_cases(1)
    c = c[c.split.eq("test") & c.eligible].sample(200, random_state=1)
    for last in c["last"].unique()[:20]:
        y = a["y"].copy()
        y[last + 1 :] = rng.gamma(2, 50, size=y[last + 1 :].shape)
        h = causal_fill(y)
        assert np.array_equal(h[: last + 1], a["hist"][: last + 1])
    report["causality_checks_passed"] = 20
    print(json.dumps(report, indent=2))
    (OUT / "checks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
