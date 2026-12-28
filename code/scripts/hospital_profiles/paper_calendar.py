"""Reproduce Fig. 2 profiles and check service, time, geography and ERIC returns.
Only aggregated results leave memory. No forecasts enter these comparisons.
"""

import numpy as np
import pandas as pd
from estate import DEST, PANEL, load_eric, roster, source
from scipy.stats import spearmanr

OUT = DEST / "figure_agent/current/data/descriptive"
GROUPS = ["acute", "other inpatient", "other clinical"]
KINDS = ["weekday", "Saturday", "Sunday", "bank holiday", "weekend"]
DAY = slice(16, 36)


def profiles(y, kind, keep):
    out = {}
    for k in KINDS:
        mask = np.isin(kind, KINDS[1:3]) if k == "weekend" else kind == k
        obs = y[keep & mask]
        count = np.isfinite(obs).sum(0)
        out[k + "_daytime"] = np.nanmean(obs[:, DAY], axis=(0, 1))
        out[k] = np.divide(
            np.nansum(obs, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0
        )
    return out


def drop(x, k):
    return 100 * (1 - x[k + "_daytime"] / x["weekday_daytime"])


def compare(x, sel):
    return np.percentile(x[sel], [25, 50, 75])


def calendar(r, groups, coords):
    with np.load(PANEL / "panel.npz") as f:
        d = pd.DatetimeIndex(f["day"][::48])
        keep = (d >= "2023-06-01") & (d < "2025-06-01")
        days = keep & ~f["clock_change"][::48]
        kind = np.select(
            [f["holiday"][::48] > 0, d.weekday == 5, d.weekday == 6],
            ["bank holiday", "Saturday", "Sunday"],
            "weekday",
        )
        y = f["y"].reshape(len(d), 48, len(r)).astype(float)
    assert [(days & (kind == k)).sum() for k in KINDS[:-1]] == [506, 105, 100, 16]
    kw = 2 * np.nanmean(y[keep], axis=(0, 1))
    by = profiles(y, kind, days)
    first = profiles(y, kind, days & (d < "2024-06-01"))
    last = profiles(y, kind, days & (d >= "2024-06-01"))
    frozen = pd.read_csv(DEST / "figure_agent/current/fig2/out/fig2a_profiles_data.csv")
    lat, lon = np.deg2rad(coords).T
    i, j = np.triu_indices(77, 1)
    g = r.group.to_numpy()
    trust = r.trust.to_numpy()
    pairs = (g[i] == g[j]) & (trust[i] != trust[j])
    i, j = i[pairs], j[pairs]
    hav = (
        np.sin((lat[i] - lat[j]) / 2) ** 2
        + np.cos(lat[i]) * np.cos(lat[j]) * np.sin((lon[i] - lon[j]) / 2) ** 2
    )
    distance = 12742 * np.arcsin(np.sqrt(hav))
    rows, spatial = [], []
    for k in KINDS:
        rate = drop(by, k)
        a, b = drop(first, k), drop(last, k)
        assert np.isfinite(rate).all()
        profile = 100 * by[k] / by["weekday"].mean(0)
        for group, mask in groups.items():
            if group != "all" and k != "weekend":
                truth = frozen[(frozen.group == group) & (frozen.day_kind == k)].sort_values("slot")
                np.testing.assert_allclose(
                    np.percentile(profile[:, mask], [25, 50, 75], axis=1).T,
                    truth[["p25_pct", "median_pct", "p75_pct"]].to_numpy(),
                    atol=0.0006,
                )
            usable = mask & np.isfinite(a) & np.isfinite(b)
            q1, med, q3 = compare(rate, mask)
            rows.append(
                dict(
                    group=group,
                    day_kind=k,
                    sites=mask.sum(),
                    days=(
                        days & (np.isin(kind, KINDS[1:3]) if k == "weekend" else kind == k)
                    ).sum(),
                    lower_than_weekday=(rate[mask] > 0).sum(),
                    p25_drop=q1,
                    median_drop=med,
                    p75_drop=q3,
                    mean_kw_median=np.median(kw[mask]),
                    share_kw=100 * kw[mask].sum() / kw.sum(),
                    night_to_day_pct=np.median(
                        100 * by[k][:10, mask].mean(0) / by[k][DAY, mask].mean(0)
                    ),
                    year_pairs=usable.sum(),
                    year_rho=spearmanr(a[usable], b[usable]).statistic
                    if k != "weekday"
                    else np.nan,
                )
            )
            if k == "weekday":
                continue
            eligible = mask[i] & mask[j]
            diff = np.abs(rate[i] - rate[j])

            def rho(which, diff=diff):
                return spearmanr(distance[which], diff[which]).statistic

            omit = [rho(eligible & (trust[i] != t) & (trust[j] != t)) for t in np.unique(trust)]
            spatial.append(
                dict(
                    group=group,
                    day_kind=k,
                    pairs=eligible.sum(),
                    distance_rho=rho(eligible),
                    omit_trust_min=min(omit),
                    omit_trust_max=max(omit),
                )
            )
    df = pd.DataFrame(rows)
    assert df.query("group!='all' and day_kind=='weekend'").median_drop.round().tolist() == [
        23,
        17,
        44,
    ]
    assert df.query("group!='all' and day_kind=='bank holiday'").median_drop.round().tolist() == [
        32,
        16,
        38,
    ]
    write("calendar", df)
    write("distance", pd.DataFrame(spatial))
    return kw


def write(name, df):
    df.to_csv(OUT / (name + ".csv"), float_format="%.8g", index=False)


def estate(r, groups, kw):
    _, e = load_eric("2023_24", r)
    raw = source("2023_24", "site")
    raw["Site Code"] = raw["Site Code"].str.strip()
    raw = raw.set_index("Site Code").reindex(r.index)

    def value(c):
        return pd.to_numeric(raw[c].str.replace(",", "", regex=False), errors="coerce").to_numpy(
            float, na_value=np.nan
        )

    area = value("Gross internal floor area (m²)")
    capacity = value("Available electrical capacity (kVA)")
    np.testing.assert_allclose(area, e.gia_m2)
    assert (capacity > 0).sum() == 51 and (area > 0).sum() == 62
    capacity[capacity <= 0] = np.nan
    spending = value("Estates and property maintenance (£)")
    finance = value("Estates and facilities finance costs (£)")
    assert np.nanmin(spending) >= 0
    fields = dict(
        area_m2=area,
        capacity_kva=capacity,
        maintenance_gbp=spending,
        maintenance_gbp_m2=spending / area,
        finance_costs_gbp=finance,
    )
    rows = []
    for group, mask in groups.items():
        for k, x in fields.items():
            ok = mask & np.isfinite(x)
            q1, med, q3 = compare(x, ok)
            rows.append(
                dict(
                    group=group,
                    measure=k,
                    n=ok.sum(),
                    zero=(x[ok] == 0).sum(),
                    p25=q1,
                    median=med,
                    p75=q3,
                    rho_kw=spearmanr(kw[ok], x[ok]).statistic,
                )
            )
    write("estates", pd.DataFrame(rows))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    r = roster().sort_values("j")
    np.testing.assert_array_equal(r.j, np.arange(77))
    s = r.group.str.replace("_", " ", regex=False)
    groups = {"all": np.ones(len(r), bool), **{k: s.eq(k).to_numpy() for k in GROUPS}}
    with np.load(DEST / "rolling/private/main.npz") as f:
        coords = f["coords"]
        np.testing.assert_array_equal(f["service"], [GROUPS.index(g) for g in s])
    assert len(r) == 77 and r.region.nunique() == 6 and r.trust.nunique() == 18
    write("regions", pd.crosstab(r.region, s).reset_index())
    kw = calendar(r, groups, coords)
    estate(r, groups, kw)


if __name__ == "__main__":
    main()
