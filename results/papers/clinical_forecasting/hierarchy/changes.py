"""Paired changes on the same trust-days. A minus B, lower favours A."""

import pandas as pd
from _plots import HERE, intervals

TEMP = "chronos_temperature_empirical"
ROWS = {
    "calendar": ("temperature vs\ncalendar", TEMP, "chronos_flag_empirical"),
    "climatology": ("daily vs typical\ntemperature", TEMP, "chronos_climatology_empirical"),
    "shared": ("past ranks vs\ncommon rank", TEMP, "chronos_temperature_shared_exact"),
    "shuffled": ("past ranks vs\nshuffled sites", TEMP, "chronos_temperature_shuffled_sites"),
    "ridge": (
        "site vs direct\nridge forecasts",
        "ridge_temperature_sites",
        "ridge_temperature_direct",
    ),
}


def main():
    df = pd.read_csv(HERE / "pairs.csv").query('metric == "crps"')
    rows = []
    for key, (_, a, b) in ROWS.items():
        d = df[(df.a == a) & (df.b == b) & (df.block_days == 14)]
        assert len(d) == 2
        rows.append(d.assign(group=key))
    intervals(
        "changes",
        pd.concat(rows),
        {k: v[0] for k, v in ROWS.items()},
        "Change in CRPS (percentage points)",
        0,
        (-3.3, 2.7),
        [-3, -2, -1, 0, 1, 2],
    )


if __name__ == "__main__":
    main()
