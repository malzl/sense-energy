"""Count forecast-window imputation exposure and weather availability on the hospital cohort."""

import json

import numpy as np
import pandas as pd
from updated_mobility import OUT, source

from sense_energy.experiments import forecast_probe as fp
from sense_energy.experiments import poc
from sense_energy.experiments.fm_covariates import WEATHER_TO_IFS, CovariateWindows


def main():
    v, _, _, matched = source()
    cfg, panel = fp.setup(tuple(matched.index))
    cfg = {**cfg, "covariates": {**cfg["covariates"], "price": False, "neso": False}}
    wx = CovariateWindows(cfg, panel, "ifs")
    origins = poc.make_origins(panel, cfg, fp.MOBILITY_START, fp.MOBILITY_END, 1)
    counts = {k: 0 for k in WEATHER_TO_IFS}
    n = 0
    imp = 0
    absent = 0
    for site in panel.sites:
        raw = panel.y_raw[site].to_numpy()
        missing_site_in_imputed = not panel.y_imp[site].notna().any()
        filled = ~np.isfinite(raw) & np.isfinite(panel.y_imp[site].to_numpy())
        for o in origins:
            y = raw[o.target_pos]
            if not (
                np.isfinite(y).all()
                and y.min() >= 0
                and y.sum() > 0
                and pd.notna(v.loc[pd.Timestamp(o.target_day), matched[site]])
                and np.isfinite(raw[o.origin_pos - 335 : o.origin_pos + 1]).sum() >= 168
            ):
                continue
            n += 1
            absent += int(missing_site_in_imputed)
            imp += int(filled[o.origin_pos - cfg["context_periods"] + 1 : o.origin_pos + 1].any())
            vals = wx.cov.ifs_block(site, o, panel.index[o.target_pos].asi8)
            for vname, k in WEATHER_TO_IFS.items():
                counts[vname] += int(np.isfinite(vals[k]).all())
    (OUT / "half_hour_source_coverage.json").write_text(
        json.dumps(
            dict(
                site_days=n,
                archive_history_contains_imputed=imp,
                archive_history_entire_site_column_absent=absent,
                fully_issued_target_weather_site_days=counts,
                initialization_utc=cfg["weather"]["ifs_run_time"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
