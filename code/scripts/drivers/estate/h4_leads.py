"""H4 extension: recovery after a level shift at longer leads (Chronos-3 Large, 683-day history).

A forecast issued k days ahead cannot see a break until k days after it, so the recovery
should take about k days longer. Daily totals of the median forecast of the native archives
(``hospital_forecast/main/chronos3/native/dXX/large_c32768.npz``, leads 1, 2, 3, 7 and 14
days) against the readings, as reading minus forecast in % of the reading; the same breaks
and measure as ``h4_recovery``. The lead-1 errors are checked against ``site_days.parquet``.

Outputs: ``h4_leads_site_days.parquet``, ``h4_leads_bins.csv``, ``h4_leads_summary.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import h4_recovery as h4  # noqa: E402

sys.path.insert(0, str(c.ROOT / "code/scripts/hospital_forecast"))
from design import load, positions  # noqa: E402

LEADS = (1, 2, 3, 7, 14)
NATIVE = c.EXPERIMENTS / "hospital_forecast/main/chronos3/native"
BINS = [(0, 7), (8, 14), (15, 28), (29, 56)]


def site_days() -> pd.DataFrame:
    _, issues, a = load("main")
    test = issues.query("split == 'test'").reset_index(drop=True)
    target, valid = positions(test)
    y = a["y"][target, test.j.to_numpy()[:, None]].astype("float64")
    frames = []
    for lead in LEADS:
        with np.load(NATIVE / f"d{lead:02d}/large_c32768.npz") as z:
            lv = list(np.round(z["levels"], 6)).index(0.5)
            med = z["forecast"][:, :, lv].astype("float64")
            row = z["row"]
        yy, ok = y[row], valid[row] & np.isfinite(y[row]) & np.isfinite(med)
        ysum = np.where(ok, yy, 0).sum(1)
        fsum = np.where(ok, med, 0).sum(1)
        frames.append(
            pd.DataFrame(
                {
                    "day": pd.to_datetime(test.day.to_numpy()[row]),
                    "site_code": test.site.to_numpy()[row],
                    "model": f"Large_d{lead:02d}",
                    "n": ok.sum(1),
                    "e": 100 * (ysum - fsum) / np.where(ysum > 0, ysum, np.nan),
                }
            )
        )
    d = pd.concat(frames, ignore_index=True)
    d = d[(d["n"] >= 46) & np.isfinite(d["e"])]
    common = d.groupby(["day", "site_code"])["model"].nunique()
    common = common[common == len(LEADS)].index
    return d.set_index(["day", "site_code"]).loc[common].reset_index()


def run() -> dict:
    sd = site_days()
    sd.to_parquet(c.OUT / "h4_leads_site_days.parquet", index=False)
    check = sd[sd["model"] == "Large_d01"].merge(
        h4.test_days().query("model == 'Large'"), on=["day", "site_code"], suffixes=("", "_ref")
    )
    br = pd.read_csv(c.OUT / "breaks.csv", parse_dates=["date"])
    br = br[(br["abs_change_pct"] >= h4.MIN_STEP) & br["site_code"].isin(sd["site_code"].unique())]
    ev = h4.events(br, sd, h4.TEST)
    models = {f"Large_d{k:02d}": f"Chronos-3 Large, {k} days ahead" for k in LEADS}
    tab = h4.bin_table(ev, BINS, models)
    tab.to_csv(c.OUT / "h4_leads_bins.csv", index=False)
    summary = {
        "site_days_each_lead": int(len(sd) // len(LEADS)),
        "lead1_check_corr": float(np.corrcoef(check["e"], check["e_ref"])[0, 1]),
        "lead1_check_rows": int(len(check)),
        "breaks": int(ev["break_id"].nunique()),
        "trusts": int(ev["trust_code"].nunique()),
        "unabsorbed": {
            m: dict(zip(g["from_day"].astype(str), g["unabsorbed"].round(3), strict=True))
            for m, g in tab.groupby("model")
        },
    }
    (c.OUT / "h4_leads_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n"
    )
    print(tab.round(3).to_string())
    print(json.dumps(summary, indent=1, default=float))
    return summary


if __name__ == "__main__":
    run()
