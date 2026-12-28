"""Which differences between places do the models agree on? Reads place_contrasts.csv, writes place_agreement.csv.

A difference counts as consistent if all models have the same sign and more than half of the models exclude zero with the 99.2%
interval (six contrasts). One row for each event or climate, kind of day and contrast.
"""

import pandas as pd
from scenario_base import HOME

NAMES = ["s2022", "s2026", "w2010", "c2018", "g4"]


def main():
    t = pd.read_csv(HOME / "place_contrasts.csv")
    t = t[t.outcome.str.startswith("change|") & ~t.contrast.str.contains("Moran")]
    t[["kind", "model", "scenario", "season", "days"]] = t.outcome.str.split("|", expand=True)
    t = t[t.scenario.isin(NAMES)]
    rows = []
    for key, g in t.groupby(["scenario", "season", "days", "contrast"], sort=False):
        n = len(g)
        up, sure = (g.difference > 0).sum(), (g.lo6 * g.hi6 > 0).sum()
        rows.append(
            (
                *key,
                n,
                up,
                sure,
                g.difference.min(),
                g.difference.max(),
                up in (0, n) and sure > n / 2,
            )
        )
    r = pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "season",
            "days",
            "contrast",
            "models",
            "positive",
            "excludes_zero",
            "smallest",
            "largest",
            "consistent",
        ],
    )
    r.to_csv(HOME / "place_agreement.csv", index=False)
    print(r.groupby("contrast").agg(tests=("consistent", "size"), consistent=("consistent", "sum")))
    print(
        r[
            r.consistent
            | (
                r.days.eq("extreme")
                & r.contrast.isin(["north", "london", "rural", "acute"])
                & r.scenario.isin(["s2026", "w2010"])
            )
        ]
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()
