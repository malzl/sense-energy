"""Median vs mean of the same archived 13-quantile forecast in physical units."""

import numpy as np
import pandas as pd
from design import DATES, load
from engineered_scores import SitePanel
from horizon_design import LEADS, path_for
from spatial import LEVELS


def mean_of_grid(q, levels):
    # Integrate Q(p) over [0,1], with linear interior and constant end tails.
    boundaries = np.r_[0, (levels[1:] + levels[:-1]) / 2, 1]
    return q @ np.diff(boundaries)


def run(study):
    out, k, a = load(study)
    test = k[k.split.eq("test")]
    panel = SitePanel(test, a)
    rows = []
    for h in LEADS:
        q = np.load(path_for(out, "chronos2_load", h), mmap_mode="r")[panel.mask]
        med = q[:, 6]
        mean = mean_of_grid(q, LEVELS)
        for arm, point in [("Archived median", med), ("mean of archived grid", mean)]:
            e = point - panel.y
            rows.append(
                dict(
                    lead=h,
                    model=arm,
                    rows=len(e),
                    site_nmae=panel.estimate("site_nmae", panel.collect(abs(e))),
                    site_bias=panel.estimate("site_bias", panel.collect(e)),
                    mae_kwh=abs(e).mean(),
                    rmse_kwh=np.sqrt(np.mean(e**2)),
                    mean_abs_shift_kwh=abs(point - med).mean(),
                    mean_shift_kwh=(point - med).mean(),
                )
            )
    dest = out / "chronos_internal"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "point_centres.csv", index=False)


if __name__ == "__main__":
    for study in DATES:
        run(study)
