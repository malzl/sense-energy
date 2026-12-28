"""How much of the difference between sites comes from the place and how much from the site?

Change of summer and winter demand in a warmer climate from the measured relation: temperature change at the
site (place) times the reaction of the site. Each part is then held at its mean. Private site values, aggregate output.
"""

import numpy as np
import pandas as pd
from response import curve, windows
from scenario_base import GROUPS, HOME, PRIVATE, panel
from sites import reaction
from weather_inputs import issued, variant


def main():
    a = panel()
    beta = reaction(a)
    T0 = windows(a, issued()[0])[:, :, 0]
    mon = a["month"][a["anchors"]]
    first = a["anchors"] < a["anchors"][0] + 365 * 48  # one full year
    rows, values = [], []
    for name in ("g2", "g3", "g4"):
        T1 = windows(a, variant(name, a)[0])[:, :, 0]
        d = curve(T1) - curve(T0)  # [issue, site, part]
        for season, months in [
            ("summer", (6, 7, 8)),
            ("winter", (12, 1, 2)),
            ("year", range(1, 13)),
        ]:
            k = np.isin(mon, list(months)) & first
            m = d[k].mean(0)
            full = (m * beta).sum(1)
            group = pd.DataFrame(beta).groupby(a["service"]).transform("mean").to_numpy()
            place = (m * group).sum(1)
            site = (m.mean(0) * beta).sum(1)
            plain = a["chp"] == 0
            values.append(
                pd.DataFrame(
                    dict(
                        climate=name,
                        season=season,
                        service=a["service"],
                        both=full,
                        place=place,
                        site=site,
                    )
                )
            )
            rows.append(
                dict(
                    climate=name,
                    season=season,
                    warming=(T1 - T0)[k].mean(),
                    warming_min=(T1 - T0)[k].mean(0).min(),
                    warming_max=(T1 - T0)[k].mean(0).max(),
                    **{GROUPS[g]: full[a["service"] == g].mean() for g in range(3)},
                    no_chp=full[plain].mean(),
                    p10=np.percentile(full, 10),
                    p90=np.percentile(full, 90),
                    r2_site=np.corrcoef(full, site)[0, 1] ** 2,
                    r2_place=np.corrcoef(full, place)[0, 1] ** 2,
                    north_south=np.corrcoef(a["coords"][:, 0], m[:, 3:].sum(1))[0, 1],
                )
            )
    pd.concat(values).to_parquet(PRIVATE / "place_and_site_values.parquet")
    t = pd.DataFrame(rows)
    t.to_csv(HOME / "place_and_site.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
