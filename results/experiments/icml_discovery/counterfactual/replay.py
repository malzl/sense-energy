"""Inject a public solar generation target. Only radiation is supplied to detectors.

This is a stress test of signal recovery on real backgrounds, independent of
the domestic weather covariates used to reconstruct local electricity demand.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from detector import HERE, aggregate, detect, site_data
from uncertainty import run


def panels():
    folder = Path.home() / ".cache/huggingface/hub/datasets--autogluon--fev_datasets/snapshots"
    file = next(
        (folder / "d3e7e720f4158eab03ebcb021f1cce779cd92acc" / "solar_with_weather/1H").glob(
            "*.parquet"
        )
    )
    x = pd.read_parquet(file).iloc[0]
    panel = pd.DataFrame(
        {"radiation": x.global_horizontal_irradiance, "power": x.target}, index=x.timestamp
    )
    out = {}
    for year in range(2017, 2023):
        q = panel.loc[f"{year}-03-01" : f"{year}-05-08"]
        q = q[(q.index.hour >= 8) & (q.index.hour < 14)]
        assert len(q) == 69 * 6 and not q.isna().any().any()
        assert q.index.is_unique and q.index.is_monotonic_increasing
        out[year] = q.to_numpy(dtype=float).reshape(69, 6, 2)
    return out


if __name__ == "__main__":
    source = panels()
    # Both exposure and target are put on the dose scale of the main study.
    # A dose of two corresponds to 8 points on the mean 2017-18 profile.
    scale = np.concatenate([source[2017], source[2018]]).mean(axis=(0, 1))
    all_rows = []
    all_intervals = []
    for year in (2025, 2026):
        data = site_data(year)
        for end in (2021, 2022):
            # Two alternative chronological replays. The second keeps the
            # 2024 calibration trace fixed and shifts the validation years.
            target_year = year - 2026 + end
            stats = []
            for b in data:
                if b["listed"]:
                    continue
                use = 2019 if b["year"] == 2024 else target_year
                assert use == 2019 or use > 2019
                ix = (
                    b["dates"].astype("datetime64[D]") - np.datetime64(f"{b['year']}-03-01")
                ).astype(int)
                assert np.all((ix >= 0) & (ix < 69))
                xy = source[use][ix] / scale * 4
                stats.extend(detect(b, replay=(xy[:, :, 0], xy[:, :, 1])))
            stats = pd.DataFrame(stats)
            table = aggregate(stats, year)
            expected = table[table.dose == 2].set_index(["group", "method", "injection"])
            intervals = pd.DataFrame(
                run(stats, "all", expected, year, shapes=["archived PV"])
                + run(
                    stats[stats.stable], "stable zero solar", expected, year, shapes=["archived PV"]
                )
            )
            extra = dict(
                year=year,
                solar_year=target_year,
                replay="primary" if end == 2021 else "shifted",
                source_correlation=np.corrcoef(source[target_year].reshape(-1, 2).T)[0, 1],
            )
            all_rows.append(table.assign(**extra))
            all_intervals.append(intervals.assign(**extra))
            print(
                year,
                target_year,
                table[(table.group == "all") & (table.dose == 2)][
                    [
                        "method",
                        "sites",
                        "untouched",
                        "detected",
                        "fixed_detected",
                        "auc",
                        "mean_offset",
                    ]
                ].to_string(index=False),
                flush=True,
            )
    pd.concat(all_rows).to_csv(HERE / "replay.csv", index=False, float_format="%.7g")
    pd.concat(all_intervals).to_csv(
        HERE / "replay_uncertainty.csv", index=False, float_format="%.7g"
    )
