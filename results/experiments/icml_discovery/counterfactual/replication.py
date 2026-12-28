"""Apply the 2026 analysis unchanged to the same period in 2025."""

import pandas as pd
from detector import HERE, aggregate, detect, site_data
from uncertainty import run

if __name__ == "__main__":
    data = site_data(2025)
    stats = pd.DataFrame([row for b in data if not b["listed"] for row in detect(b)])
    table = aggregate(stats, 2025)
    table = table[table.injection != "daily check"]
    expected = table[table.dose == 2].set_index(["group", "method", "injection"])
    df = pd.DataFrame(
        run(stats, "all", expected, 2025)
        + run(stats[stats.stable], "stable zero solar", expected, 2025)
    )
    table.to_csv(HERE / "detector_2025.csv", index=False, float_format="%.7g")
    df.to_csv(HERE / "uncertainty_2025.csv", index=False, float_format="%.7g")
    print(
        table[(table.group == "all") & (table.dose == 2) & (table.injection == "local")][
            ["method", "injection", "sites", "untouched", "detected", "fixed_detected", "auc"]
        ].to_string(index=False)
    )
    print(df[(df.group == "all") & (df.minus == "hourly")].round(3).to_string(index=False))
