"""Where a forecast improves, including reliability within sites and on event dates."""

import argparse

import numpy as np
import pandas as pd
from design import DATES, load, positions
from engineered_scores import SitePanel
from horizon_design import TZ, path_for


def run(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")].reset_index(drop=True)
    t, ok = positions(test)
    y = a["y"][t, test.j.to_numpy()[:, None]]
    clock = pd.to_datetime(a["utc"], unit="ns", utc=True).tz_convert(TZ)
    day = clock.tz_localize(None).normalize()
    trained = (day >= DATES[study][0]) & (day <= DATES[study][1])
    high = np.nanquantile(a["y"][trained], 0.90, axis=0)[test.j.to_numpy(), None]
    schedule = test.scheduled.to_numpy()
    groups = {
        "scheduled": schedule,
        "bank holidays": test.holiday,
        "heatwaves": test.heatwave,
        "cold spells": test.cold_spell,
        "high import": schedule[:, None] & (y > high) & ok,
        "winter scheduled": schedule & test.day.dt.month.isin([12, 1, 2]),
        "weekends scheduled": schedule & (test.day.dt.weekday >= 5),
    }
    if study == "mobility":
        threshold = k[k.split.eq("train")].groupby("site").log_visits.quantile(0.9)
        groups["high footfall"] = schedule & test.log_visits.gt(test.site.map(threshold))
    panels = {g: SitePanel(test, a, selection=z) for g, z in groups.items() if np.any(z)}
    dest = out / "engineering"
    scores, paired, sites = [], [], []
    for h in (1, 7, 14):
        folder = dest / f"d{h:02d}"
        paths = {
            "chronos": path_for(out, "chronos2_load", h),
            "tree": path_for(out, "lgb_q_calendar", h),
            "emos": dest / f"cal_d{h:02d}_emos.npy",
            "selected": dest / f"cal_d{h:02d}_selected.npy",
            "learned_pair": folder / "stack_learned_pair.npy",
            "fixed_season_pair": folder / "resp_season_area.npy",
            "transformed_inputs": folder / "stack_transformed_inputs.npy",
        }
        for label, panel in panels.items():
            stored = {}
            for arm, path in paths.items():
                q = np.load(path, mmap_mode="r")
                if arm == "fixed_season_pair":
                    q = 0.5 * q + 0.5 * np.load(paths["chronos"], mmap_mode="r")
                metrics, b = panel.evaluate(q)
                scores.append(dict(lead=h, model=arm, group=label, **metrics))
                if arm in {
                    "emos",
                    "selected",
                    "learned_pair",
                    "fixed_season_pair",
                    "transformed_inputs",
                }:
                    for ref in (
                        ["chronos", "learned_pair"] if arm == "transformed_inputs" else ["chronos"]
                    ):
                        paired.extend(
                            dict(lead=h, model=arm, reference=ref, group=label, **r)
                            for r in panel.compare(b, stored[ref])
                            if r["metric"] in {"site_ncrps", "coverage80", "site_bias"}
                        )
                if label == "scheduled":
                    n = panel.n.sum(0)
                    d = panel.total.sum(0)
                    for i, name in enumerate(panel.names):
                        if d[i] <= 0:
                            continue
                        entry = dict(
                            lead=h,
                            model=arm,
                            site=name,
                            readings=int(n[i]),
                            site_ncrps=100 * b["site_ncrps"][:, i].sum() / d[i],
                            site_bias=100 * b["site_bias"][:, i].sum() / d[i],
                        )
                        for pct in [50, 80, 90]:
                            entry[f"coverage{pct}"] = 100 * b[f"coverage{pct}"][:, i].sum() / n[i]
                        sites.append(entry)
                stored[arm] = b
        print(study, h, "residuals", flush=True)
    for name, data in [("regimes", scores), ("regime_paired", paired), ("site_reliability", sites)]:
        pd.DataFrame(data).to_csv(dest / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", choices=list(DATES), nargs="+", default=list(DATES))
    for study in p.parse_args().studies:
        run(study)
