"""Explainer data: the typical weekday profile in midwinter and midsummer.

For sites without on-site generation or solar (whole supply), each site's mean weekday profile
(not bank holidays, not 24 Dec-1 Jan) in December-January and in June-July, in % of the site's
mean import over the two periods; the median across sites for each half-hour. Also the median
local sunrise and sunset of the sites in each period. Writes profiles.csv and profiles.json.
"""

import json

import common as c
import numpy as np
import pandas as pd


def main():
    kw = c.load_kw()
    sites = c.site_table()
    sites = sites[
        ~sites.is_chp & ~sites.has_pv & sites.supply_ok & sites.site_code.isin(kw.columns)
    ]
    sites = sites[kw[sites.site_code].notna().mean().ge(0.3).to_numpy()].reset_index(drop=True)
    cube, dates, _ = c.day_slot_cube(kw[sites.site_code])
    hol = c.bank_holidays()
    wk = (dates.dayofweek < 5) & ~dates.isin(hol) & ~c.christmas_window(dates)
    periods = {"winter": dates.month.isin([12, 1]), "summer": dates.month.isin([6, 7])}
    both = wk & (periods["winter"] | periods["summer"])
    scale = np.nanmean(cube[both], axis=(0, 1))
    rows = []
    sun = {}
    rise, sset = c.sun_times(dates, sites.latitude.to_numpy(), sites.longitude.to_numpy())
    off = c.utc_offset_minutes(dates)[:, None]
    for name, m in periods.items():
        prof = np.nanmean(cube[wk & m], axis=0) / scale[None, :] * 100  # 48 x sites
        med = np.nanmedian(prof, axis=1)
        q1, q3 = np.nanquantile(prof, [0.25, 0.75], axis=1)
        for h in range(48):
            rows.append(dict(period=name, slot=h, median=med[h], q1=q1[h], q3=q3[h]))
        sun[name] = dict(
            sunrise=float(np.median((rise + off)[m])), sunset=float(np.median((sset + off)[m]))
        )
    out = pd.DataFrame(rows)
    out.to_csv(c.OUT / "profiles.csv", index=False)
    (c.OUT / "profiles.json").write_text(json.dumps(dict(sites=len(sites), sun=sun), indent=2))
    print(out.pivot(index="slot", columns="period", values="median").round(1).T.to_string())
    print(sun)


if __name__ == "__main__":
    main()
