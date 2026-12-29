"""Hot days and warm nights at NHS sites against the age and income of the areas from which their visitors come.

    python home_areas.py      writes scenarios/places/home_areas_overlap.csv (aggregate shares only)
Visit areas of hospitals are matched to the largest NHS site within 1 km. Age and income are census values of the home areas of
the visitors, not characteristics of the visitors. The same sites are also ranked with the people within 5 km.
"""

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import rankdata

ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]
HOME = ROOT / "results/experiments/clinical_review/profiles/scenarios"


def main():
    v = pd.read_parquet(ROOT / "code/data/interim/visit_areas.parquet")
    s = pd.read_parquet(HOME / "private/city_heat_sites.parquet")
    vx, vy = (
        (v.x, v.y)
        if v.x.abs().max() > 200
        else Transformer.from_crs(4326, 27700, always_xy=True).transform(
            v.x.to_numpy(), v.y.to_numpy()
        )
    )
    d = np.hypot(
        1000 * s.x.to_numpy()[None] - np.asarray(vx)[:, None],
        1000 * s.y.to_numpy()[None] - np.asarray(vy)[:, None],
    )
    size = np.where(d < 1000, s.area.to_numpy()[None], -1)
    ok = size.max(1) > 0
    a, b = v[ok].reset_index(drop=True), s.iloc[size.argmax(1)[ok]].reset_index(drop=True)
    far = a[["tra_n10000", "tra_n20000", "tra_n50000", "tra_n100000", "tra_ntourist"]].sum(axis=1)
    trust = pd.factorize(b.trust_code)[0]
    w = np.vstack(
        [
            np.ones(trust.max() + 1),
            np.random.default_rng(1).exponential(size=(3999, trust.max() + 1)),
        ]
    )[:, trust]
    w /= w.sum(1, keepdims=True)

    def rho(x, y):
        x, y = rankdata(x), rankdata(y)
        p, q = w @ x, w @ y
        return (w @ (x * y) - p * q) / np.sqrt((w @ x**2 - p**2) * (w @ y**2 - q**2))

    def both(x, y):
        x, y = ((rankdata(z) > len(z) * 2 / 3).astype(float) for z in (x, y))
        return 100 * (w @ (x * y))

    home = rankdata(a.age_age_t75pl_pct) + rankdata(a.inc_hh_i1_pct)
    near = rankdata(b.age75_5km) + rankdata(b.bad_health_5km)
    out = []
    for heat, x in (("hot days", b.hot_city), ("warm nights", b.night_city)):
        for people, y in (("home areas of visitors", home), ("within 5 km", near)):
            for measure, r in (("both high (%)", both(x, y)), ("rank correlation", rho(x, y))):
                lo, hi = np.percentile(r[1:], [2.5, 97.5])
                out.append(
                    dict(
                        heat=heat,
                        people=people,
                        measure=measure,
                        value=r[0],
                        lo=lo,
                        hi=hi,
                        areas=len(a),
                    )
                )
    t = pd.DataFrame(out)
    t.to_csv(HOME / "places/home_areas_overlap.csv", index=False, float_format="%.4g")
    print(t.round(2).to_string())
    print(
        "share of visits from more than 5 km (median)",
        round(far.median(), 1),
        "acute",
        round(far[b.kind.astype(str).str.contains("cute")].median(), 1),
    )


if __name__ == "__main__":
    main()
