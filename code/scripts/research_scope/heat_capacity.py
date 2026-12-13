"""Size partial heat electrification against the saved 2023/24 headroom profiles.

Run from the project environment. Prints aggregate scenario counts only.
"""

import json

import numpy as np
import pandas as pd

from sense_energy.analysis import estates


def main() -> None:
    sites = pd.read_csv(estates.OUT_DIR / "heat_pump_headroom_panel.csv").set_index("site_code")
    sites = sites.loc[sites["headroom_status"] == "included"]
    profiles = pd.read_parquet(estates.OUT_DIR / "heat_pump_profiles.parquet")
    profiles = profiles.loc[profiles["site_code"].isin(sites.index)].copy()
    by_site = profiles.groupby("site_code")
    # The original scenario fills missing base demand with the site's mean.
    base = profiles["now_kw"].fillna(by_site["now_kw"].transform("mean"))
    hp = profiles["hp_kw"] - base  # hp_kw in the archive is total post-conversion demand.
    if hp.isna().any() or (hp < -1e-6).any():
        raise ValueError("Incomplete or inconsistent heat-pump increment")
    site = profiles["site_code"]
    capacity = site.map(sites["capacity_kw"])
    peaks = profiles["hp_kw"].groupby(site).max().reindex(sites.index)
    np.testing.assert_allclose(peaks, sites["peak_hp_kw"])
    fractions = (0, 0.1, 0.25, 0.5, 0.75, 1)
    counts = {
        f"{f:.0%}": int(((base + f * hp) > capacity).groupby(site).any().sum()) for f in fractions
    }

    # A separate upper bound: an arbitrarily modulating heat pump supplies what
    # fits in the connection each half-hour, backup heat supplies the balance.
    cop = estates.cop_ashp(profiles["temp_c"], estates.DEFAULTS["flow_temp_c"])
    heat_kwh = hp * cop / 2
    backup_kwh = (hp - np.minimum(hp, (capacity - base).clip(lower=0))) * cop / 2
    share = backup_kwh.groupby(site).sum() / heat_kwh.groupby(site).sum()
    binding = share[share > 0]
    print(
        json.dumps(
            {
                "sites": len(sites),
                "half_hours_per_site": sorted(by_site.size().unique().tolist()),
                "base_intervals_with_mean_fill_pct": 100 * profiles["now_kw"].isna().mean(),
                "sites_exceeding_at_fixed_heat_fraction": counts,
                "backup_thermal_pct_all_sites_energy_weighted": 100
                * backup_kwh.sum()
                / heat_kwh.sum(),
                "backup_thermal_pct_binding_sites_median": 100 * binding.median(),
                "backup_thermal_pct_binding_sites_max": 100 * binding.max(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
