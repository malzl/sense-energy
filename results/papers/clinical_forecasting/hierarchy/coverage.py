"""Coverage of the central 80% intervals at each aggregation level."""

import pandas as pd
from _plots import HERE, intervals

ROWS = {
    "chronos_flag_empirical": "calendar,\npast ranks",
    "chronos_temperature_shared_exact": "temperature,\ncommon rank",
    "chronos_temperature_empirical": "temperature,\npast ranks",
    "ridge_temperature_sites": "site ridge\nforecasts",
    "ridge_temperature_direct": "direct ridge\nforecasts",
}


def main():
    df = pd.read_csv(HERE / "scores.csv")
    df["group"] = df.model + "_" + df.arm + "_" + df.method
    fields = [
        "group",
        "model",
        "arm",
        "method",
        "target",
        "coverage80",
        "coverage80_lo",
        "coverage80_hi",
    ]
    df = df.loc[df.group.isin(ROWS), fields].rename(
        columns={"coverage80": "estimate", "coverage80_lo": "lo", "coverage80_hi": "hi"}
    )
    assert len(df) == 2 * len(ROWS)
    intervals(
        "coverage",
        df,
        ROWS,
        "80% interval coverage (% of outcomes)",
        80,
        (67, 94),
        [70, 75, 80, 85, 90],
    )


if __name__ == "__main__":
    main()
