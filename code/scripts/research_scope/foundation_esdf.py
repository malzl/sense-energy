"""Score frozen checkpoints on each public European/PJM series and all four ESDF subsets."""

import sys

import numpy as np
import pandas as pd
from fm_worker import load_new_model, run_new_model

from sense_energy.config import REPORTS_DIR
from sense_energy.experiments import esdf_check as esdf


def run(family):
    model = load_new_model(family)
    out = REPORTS_DIR / "foundation_comparison"
    scores, days = [], []
    for region in esdf.REGIONS.values():
        for name in esdf.series_names(region):
            _, test, frame, scale = esdf.prepare(region, name)
            y = test.load[:, 7, :]
            masks = esdf.subset_masks(region, test)
            for n in (7, 28):
                inputs = esdf.chronos_inputs(test, frame, scale, n)
                x = np.stack([a["target"] for a in inputs])
                cov = np.stack(
                    [
                        np.r_[a["past_covariates"]["temp"], a["future_covariates"]["temp"]]
                        for a in inputs
                    ]
                )[:, None, :]
                q, _ = run_new_model(family, x, 24, cov, 32, [0.5], model)
                pred = q[:, :, 0]
                label = f"{family}, {n} days"
                base = {"region": region.key, "series": name, "model": label}
                offset = scale[1] / (scale[0] - scale[1])
                scores.extend(
                    {**base, "subset": s, **esdf.score(y, pred, mask, offset)}
                    for s, mask in masks.items()
                )
                days.append(
                    pd.DataFrame(
                        {
                            **base,
                            "target_day": test.target_day,
                            "mae": abs(pred - y).mean(axis=1),
                            "cold": test.cold,
                            "hot": test.hot,
                            "in_window": masks["paper window"],
                        }
                    )
                )
    s = pd.DataFrame(scores)
    s.to_csv(out / f"{family}_esdf_series.csv", index=False)
    pd.concat(days, ignore_index=True).to_parquet(out / f"{family}_esdf_daily.parquet", index=False)
    esdf.holiday_table(pd.concat(days, ignore_index=True)).to_csv(
        out / f"{family}_esdf_holidays.csv", index=False
    )
    reference = pd.read_csv(esdf.OUT_DIR / "scores.csv")
    esdf.summarise(pd.concat([reference, s], ignore_index=True)).to_csv(
        out / f"{family}_esdf_comparison.csv", index=False
    )


if __name__ == "__main__":
    run(sys.argv[1])
