"""Re-score the archived seasonal probes after freezing inputs before the first event."""

import numpy as np
import pandas as pd

from sense_energy.config import REPORTS_DIR

RESPONSE = REPORTS_DIR / "temperature_response_forecast"


def main():
    sites = pd.read_csv(RESPONSE / "site_metadata_91.csv").set_index("site_code")
    sites = sites.index[sites.site_group.ne("on-site CHP")]
    events = pd.read_csv(REPORTS_DIR / "extreme_events/event_site_days.csv", parse_dates=["date"])
    events["uplift"] = 100 * (events.kw / events.ref_kw.clip(lower=1e-6) - 1)
    events = events[events.site_code.isin(sites) & events.uplift.between(-100, 200)]
    saved = pd.read_csv(RESPONSE / "counterfactual_site_slopes.csv").set_index(
        ["model", "site_code"]
    )
    results = []
    for model in ["chronos2", "t0gamma", "timestral"]:
        f = pd.read_parquet(
            RESPONSE / "cache" / f"{model}_1b.parquet",
            columns=["site_code", "local_date", "delta_t", "point"],
        )
        f["local_date"] = pd.to_datetime(f.local_date)
        grid = f.groupby(["site_code", "local_date", "delta_t"]).point.mean().unstack()
        rel = 100 * grid.sub(grid[0], axis=0).div(grid[0].clip(lower=1e-6), axis=0)
        dates = rel.index.get_level_values("local_date")
        # Match the warm and cool origin sets used for the saved seasonal slopes.
        warm = dates.month.isin([6, 7, 9])
        for event, probe, field in [
            ("heatwave", ((rel[16] - rel[4]) / 12)[warm], "cf_heat_slope_warmctx_pct"),
            (
                "cold spell",
                ((rel[-14] / 14 + rel[-18] / 18) / 2)[~warm],
                "cf_cold_slope_coolctx_pct",
            ),
        ]:
            history = events[(events.type == event) & (events.date < "2025-06-01")]
            future = events[(events.type == event) & (events.date >= "2025-06-01")]
            first = future.date.min()
            early = probe[probe.index.get_level_values("local_date") < first]
            table = pd.concat(
                {
                    "surge": future.groupby("site_code").uplift.mean(),
                    "historical": history.groupby("site_code").uplift.mean(),
                    "published_probe": saved.loc[model, field],
                    "all_probes": probe.groupby("site_code").mean(),
                    "prior_probes": early.groupby("site_code").mean(),
                },
                axis=1,
            ).dropna()
            np.testing.assert_allclose(table.all_probes, table.published_probe, atol=2e-6)
            corr = table.corr().surge
            results.append(
                dict(
                    model=model,
                    event=event,
                    sites=len(table),
                    first_event_day=first.date(),
                    archived_probe_count=probe.index.get_level_values("local_date").nunique(),
                    prior_probe_dates=",".join(
                        early.index.get_level_values("local_date")
                        .unique()
                        .sort_values()
                        .strftime("%Y-%m-%d")
                    ),
                    archived_r=corr.published_probe,
                    before_first_event_r=corr.prior_probes,
                    historical_event_r=corr.historical,
                )
            )
    pd.DataFrame(results).to_csv(RESPONSE / "pre_event_probe_check.csv", index=False)


if __name__ == "__main__":
    main()
