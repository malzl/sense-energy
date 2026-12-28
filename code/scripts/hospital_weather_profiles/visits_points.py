"""Averages over 50 km hexagons (at least three sites of two or more trusts) for the exploratory maps."""

import numpy as np
import pandas as pd
from estate_efficiency import EXPLORE, controls, flags, year
from visit_areas import areas

SIDE = 27_000.0


def hexagon(x, y):
    w, h = SIDE * 3**0.5, 1.5 * SIDE
    best = None
    for shift in (0, 1):
        r = 2 * np.round((y / h - shift) / 2) + shift
        c = np.round(x / w - 0.5 * shift) + 0.5 * shift
        d = (x - c * w) ** 2 + (y - r * h) ** 2
        best = (
            (d, c * w, r * h)
            if best is None
            else tuple(
                np.where(d < best[0], a, b) for a, b in zip((d, c * w, r * h), best, strict=True)
            )
        )
    return best[1], best[2]


def main():
    import geopandas as gp

    e = flags(year("2024_25"))
    e = e[e.latitude.notna()].reset_index(drop=True)
    p = gp.GeoSeries(gp.points_from_xy(e.longitude, e.latitude), crs=4326).to_crs(27700)
    e["x"], e["y"] = p.x.to_numpy(), p.y.to_numpy()
    for k in ("elec", "heat"):
        ok = e[k] > 5
        X = controls(e[ok])
        z = np.log(e.loc[ok, k])
        e.loc[ok, k + "_peer"] = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]
    a = areas()
    a = a[a.days.eq(366) & a.median_visits.ge(50)].copy()
    a["far"] = a["tra_n20000"] + a["tra_n50000"] + a["tra_n100000"] + a["tra_ntourist"]
    a["trust_code"] = a.trust_code.fillna(pd.Series(a.index.astype(str), a.index))
    rows = []
    for d, metrics in ((e, ("elec_peer", "heat_peer", "led_pct", "over")), (a, ("far",))):
        for m in metrics:
            s = d[d[m].notna()]
            hx, hy = hexagon(s.x.to_numpy(), s.y.to_numpy())
            g = s.assign(hx=hx.round(), hy=hy.round()).groupby(["hx", "hy"])
            t = g.agg(
                value=(m, "mean"), sites=(m, "size"), trusts=("trust_code", "nunique")
            ).reset_index()
            t = t[t.sites.ge(3) & t.trusts.ge(2)]
            if m.endswith("_peer"):
                t["value"] = 100 * np.expm1(t["value"])
            rows.append(t.assign(metric=m))
    out = pd.concat(rows)
    out.to_csv(EXPLORE / "data/hexagons.csv", index=False, float_format="%.5g")
    print(out.groupby("metric").value.describe().round(1).to_string())


main()
