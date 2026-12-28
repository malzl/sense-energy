"""Where do heat, hospital buildings in bad condition and vulnerable people come together? NHS sites in England, no meter data.

Three indicators for each clinical site (ERIC 2025/26; mean of percentile ranks, 0 to 100):
  heat      days per summer with a maximum above 25 deg C (ERA5, June to August 2023 to 2025)
  building  half severe backlog per m2, half age of the building
  people    within 5 km: half share of people aged 75 or over, half share in bad or very bad health (Census 2021), as population-weighted sums
High = upper third of all sites. Chance: 1 in 27 for all three if they were independent.
People: every small area (LSOA) belongs to its nearest acute hospital. This is not a real catchment area.
ERA5 has cells of about 30 km and does not contain the extra heat of cities.

    python risk_map.py       writes places/{risk_overlap,risk_people,risk_sensitivity,risk_regions}.csv and places/risk_maps.npz (smoothed, 40 km)
"""

import sys

import numpy as np
import pandas as pd
from base import OUT, PRIVATE, ROOT, era5_days, metric
from scipy.spatial import cKDTree

sys.path.insert(0, str(ROOT / "code/scripts/estates"))
from who_does_well import table  # noqa: E402

YEARS, DRAWS = (2023, 2024, 2025), 1999
AREAS = ROOT / "code/data/external/lsoa21_places/lsoa21_places.parquet"


def rank(v):
    return 100 * pd.Series(np.asarray(v, float)).rank(pct=True).to_numpy()


def load():
    d = table("2025_26").drop_duplicates("site_code")
    n = pd.read_parquet(PRIVATE / "places_neighbourhood.parquet").drop_duplicates("site_code")
    d = d.merge(
        n[["site_code", "x", "y", "imd_5km", "age75_5km", "bad_health_5km", "density_5km"]],
        on="site_code",
    )
    d = d[d.latitude.notna() & d.mean_build_year.notna() & d.severe.notna()].reset_index(drop=True)
    d["hot"] = np.mean(
        [
            (era5_days(d.latitude, d.longitude, f"{y}-06-01", f"{y}-08-31", "t_max")[1] > 25).sum(0)
            for y in YEARS
        ],
        0,
    )
    d["night"] = np.mean(
        [
            (era5_days(d.latitude, d.longitude, f"{y}-06-01", f"{y}-08-31", "t_min")[1] > 15).sum(0)
            for y in YEARS
        ],
        0,
    )
    d["heat"] = rank(d.hot)
    d["building"] = rank((rank(d.severe / d.area) + rank(-d.mean_build_year)) / 2)
    d["people"] = rank((rank(d.age75_5km) + rank(d.bad_health_5km)) / 2)
    return d


def draws(trust):
    code, names = pd.factorize(trust)
    w = np.random.default_rng(20261228).exponential(size=(DRAWS + 1, len(names)))
    w[0] = 1
    return w[:, code]


def overlap(d, top=2 / 3, keys=("heat", "building", "people")):
    W, H = draws(d.trust_code), np.stack([d[k] > 100 * top for k in keys], 1)
    rows = []
    for name, v in [
        ("all three", H.all(1)),
        ("heat and building", H[:, 0] & H[:, 1]),
        ("heat and people", H[:, 0] & H[:, 2]),
        ("building and people", H[:, 1] & H[:, 2]),
        ("none", ~H.any(1)),
    ]:
        p = 1 - top
        chance = {"all three": p**3, "none": top**3}.get(name, p**2)
        r = 100 * (W @ v) / W.sum(1)
        rows.append(
            (name, len(d), int(v.sum()), r[0], *np.percentile(r[1:], [2.5, 97.5]), 100 * chance)
        )
    return pd.DataFrame(
        rows, columns=["overlap", "sites", "high", "share", "lo", "hi", "chance"]
    ), H


def smooth(d, keys, width=20.0):
    """Gaussian average of the ranks on a 5 km grid; cells with fewer than 10 sites (effective number) stay empty."""
    x, y = np.arange(80, 660, 5.0), np.arange(0, 660, 5.0)
    gx, gy = np.meshgrid(x, y)
    w = np.exp(
        -(
            ((gx[..., None] - d.x.to_numpy()) ** 2 + (gy[..., None] - d.y.to_numpy()) ** 2)
            / (2 * width**2)
        )
    )
    n = w.sum(-1) ** 2 / (w**2).sum(-1)
    near = np.sqrt(
        (gx[..., None] - d.x.to_numpy()) ** 2 + (gy[..., None] - d.y.to_numpy()) ** 2
    ).min(-1)
    out = {
        k: np.where((n >= 10) & (near < 40), (w * d[k].to_numpy(float)).sum(-1) / w.sum(-1), np.nan)
        for k in keys
    }
    return dict(x=x, y=y, **out)


def people(d):
    """Which people have a nearest acute hospital with high heat, an old building in bad condition, or both?"""
    a = pd.read_parquet(AREAS)
    h = d[d.kind.eq("acute")].reset_index(drop=True)
    far, i = cKDTree(h[["x", "y"]]).query(a[["x", "y"]])
    # Thirds among acute hospitals only, because each area is given to an acute hospital.
    hot, bad = (h[k].rank(pct=True).to_numpy() > 2 / 3 for k in ("hot", "building"))
    risk = {"heat": hot[i], "building": bad[i], "both": (hot & bad)[i]}
    fifth = pd.qcut(a.imd.rank(method="first"), 5, labels=False).to_numpy()
    who = {
        "all people": a.people.to_numpy(float),
        "aged 75 or over": a.a75.to_numpy(float),
        "in bad health": a.bad.to_numpy(float),
        "in fuel poverty (homes)": a.fuelpoor.fillna(0).to_numpy(float),
    }
    who |= {
        n: a.people.to_numpy(float) * (fifth == k)
        for k, n in enumerate(
            (
                "least deprived fifth",
                "second least deprived",
                "middle fifth",
                "second most deprived",
                "most deprived fifth",
            )
        )
    }  # a high IMD score = deprived
    W, rows = draws(h.trust_code)[:, i], []
    for name, n in who.items():
        for r, v in risk.items():
            s = 100 * (W @ (n * v)) / (W @ n)
            t = 100 * (W @ (who["all people"] * v)) / (W @ who["all people"])
            rows.append(
                (
                    name,
                    r,
                    n.sum() / 1e6,
                    s[0],
                    *np.percentile(s[1:], [2.5, 97.5]),
                    s[0] - t[0],
                    *np.percentile((s - t)[1:], [2.5, 97.5]),
                    n[v].sum() / 1e6,
                )
            )
    print(
        "acute hospitals",
        len(h),
        "median distance km",
        np.median(far).round(1),
        "hospitals with both",
        int((hot & bad).sum()),
    )
    return pd.DataFrame(
        rows,
        columns=[
            "who",
            "risk",
            "millions",
            "share",
            "lo",
            "hi",
            "difference",
            "diff_lo",
            "diff_hi",
            "millions_at_risk",
        ],
    )


def main():
    pd.set_option("display.width", 200)
    d = load()
    print(
        len(d),
        "sites",
        d.trust_code.nunique(),
        "trusts; rank correlation\n",
        d[["hot", "night", "building", "people", "age75_5km", "bad_health_5km", "imd_5km"]]
        .corr("spearman")
        .round(2)
        .to_string(),
    )
    t, H = overlap(d)
    d["all_three"], d["two"] = 100.0 * H.all(1), 100.0 * (H.sum(1) >= 2)
    t.to_csv(OUT / "risk_overlap.csv", index=False)
    print(t.round(1).to_string(index=False))
    rows = []
    d["old"], d["backlog"], d["poor"], d["ill"], d["nights"] = (
        rank(-d.mean_build_year),
        rank(d.severe / d.area),
        rank(d.imd_5km),
        rank(d.bad_health_5km),
        rank(d.night),
    )
    d["aged"] = rank(d.age75_5km)
    d["very_hot"] = rank(
        np.mean(
            [
                (
                    era5_days(d.latitude, d.longitude, f"{y}-06-01", f"{y}-08-31", "t_max")[1] > 28
                ).sum(0)
                for y in YEARS
            ],
            0,
        )
    )
    d["city"] = rank(
        (d.heat + rank(d.density_5km)) / 2
    )  # density stands for the heat of cities, which ERA5 does not contain
    for name, keys, top in [
        ("main", ("heat", "building", "people"), 2 / 3),
        ("upper quarter", ("heat", "building", "people"), 0.75),
        ("backlog only", ("heat", "backlog", "people"), 2 / 3),
        ("age of building only", ("heat", "old", "people"), 2 / 3),
        ("people 75 or over", ("heat", "building", "aged"), 2 / 3),
        ("bad health", ("heat", "building", "ill"), 2 / 3),
        ("deprivation", ("heat", "building", "poor"), 2 / 3),
        ("warm nights", ("nights", "building", "people"), 2 / 3),
        ("above 28 deg C", ("very_hot", "building", "people"), 2 / 3),
        ("hot days and dense places", ("city", "building", "people"), 2 / 3),
        ("dense places, deprivation", ("city", "building", "poor"), 2 / 3),
    ]:
        rows.append(overlap(d, top, keys)[0].assign(version=name))
    s = pd.concat(rows)
    s.to_csv(OUT / "risk_sensitivity.csv", index=False)
    print(
        s[
            s.overlap.isin(
                ["all three", "heat and people", "heat and building", "building and people"]
            )
        ]
        .assign(
            v=lambda q: [
                f"{a:.1f} [{b:.1f},{c:.1f}] ({e:.1f})"
                for a, b, c, e in zip(q.share, q.lo, q.hi, q.chance, strict=False)
            ]
        )
        .pivot(index="version", columns="overlap", values="v")
        .to_string()
    )
    region = d.commissioning_region.astype(str).str.title().str.replace(" Commissioning Region", "")
    g = (
        d.assign(region=region)
        .groupby("region")[["hot", "heat", "building", "people", "all_three"]]
        .mean()
        .assign(sites=region.value_counts())
    )
    g.to_csv(OUT / "risk_regions.csv")
    print(g.round(1).to_string())
    p = people(d)
    p.to_csv(OUT / "risk_people.csv", index=False)
    print(p.round(2).to_string(index=False))
    np.savez(OUT / "risk_maps.npz", **smooth(d, ["heat", "building", "people", "all_three", "two"]))
    assert metric


if __name__ == "__main__":
    main()
