"""Per-trust changes of the audit's donor-only visit replay (protocol H7), for the transfer figure.

    AUDIT_JOBS=8 nice -n 19 .venv/bin/python code/scripts/hospital_forecast_v2/visits_by_trust.py

Reruns results/papers/hospital_forecasting_audit/visit_transfer.py unchanged (15 recipient trusts,
each excluded from fitting, 31 sites, Nov-Dec 2024, lead 1) and keeps, for every recipient trust
(anonymous index), the equal-site mean WIS of each arm in % of the site's pre-test mean and the
change against the baseline. Writes results/experiments/hospital_forecast_v2/visits/by_trust.csv
and checks that the equal-trust mean reproduces the audit's aggregate.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "results/papers/hospital_forecasting_audit"
sys.path.insert(0, str(AUDIT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import visit_transfer as V  # noqa: E402

OUT = ROOT / "results/experiments/hospital_forecast_v2/visits"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, xs = V.panel()
    with ThreadPoolExecutor(max_workers=int(os.environ.get("AUDIT_JOBS", "8"))) as pool:
        jobs = [
            pool.submit(V.fit, meta, xs, h, a) for h in sorted(meta.trust.unique()) for a in V.ARMS
        ]
        res = pd.concat([j.result() for j in jobs])
    rows = []
    for metric in ("wis", "mae", "p90"):
        f = res[["arm", "trust", "j"]].copy()
        f["loss"] = 100 * res[metric] / res.norm
        s = f.groupby(["trust", "j", "arm"]).loss.mean().unstack().groupby(level="trust").mean()
        for arm in V.ARMS:
            for t, v in s[arm].items():
                rows.append(
                    dict(
                        metric=metric,
                        arm=arm,
                        trust=int(t),
                        loss=v,
                        change=v - s.loc[t, "base"],
                        sites=int(meta[meta.trust.eq(t)].j.nunique()),
                    )
                )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "by_trust.csv", index=False)
    check = t[t.metric.eq("wis")].groupby("arm").loss.mean()
    ref = pd.read_csv(AUDIT / "visit_transfer.csv").query("period == 'both' and metric == 'wis'")
    np.testing.assert_allclose(check[ref.arm].to_numpy(), ref.equal_trust.to_numpy(), rtol=1e-3)
    print(t[t.metric.eq("wis") & t.arm.eq("visits")].round(3).to_string(index=False))
    print(V.ATTRIBUTION)


if __name__ == "__main__":
    main()
