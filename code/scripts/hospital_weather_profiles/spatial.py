"""Do hospital load profiles differ by place in England, before and after controls?

Per site, ordinary weekdays June 2023 to 8 May 2026, demand as % of the site's weekday mean:
  profile   48 half-hours
  weekend   weekend mean as % of the weekday mean
  cold      points of weekday mean per degree below 12 C (ERA5 daily mean), positive = more demand
  hot       the same per degree above 16 C
"Same weather" replaces each site's daily temperature and irradiance by the mean of all 77 sites,
through the site's own fitted response at each half-hour.

Tests treat trusts as the unit: region and position labels are shuffled between whole trusts.
Writes aggregates to fig5_weather/data/spatial_*.csv and per-site values to private/ (stay here).
"""

import numpy as np
import pandas as pd
from profiles import HOME, demand, load, roster, weather
from regions import REGION

RNG = np.random.default_rng(20261222)
DRAWS = 1999
KNOTS = (5, 10, 15, 20)


def basis(t, s):
    return np.stack([np.ones_like(t), t, *[np.maximum(t - k, 0) for k in KNOTS], s / 100], -1)


def features():
    a = load("main")
    r = pd.read_csv(HOME.parents[4] / "hospital_forecast_v2/roster.csv").sort_values("j")
    assert r.site.tolist() == roster()
    dates, y, service = demand()
    p = 100 * y / np.nanmean(y, (0, 1))
    w = weather(roster())
    t, s = (w[k].reindex(dates).to_numpy() for k in ("temperature", "irradiance"))
    raw, same = np.nanmean(p, 0), np.empty((48, 77))
    tc, sc = t.mean(1), s.mean(1)
    cold, hot = np.empty(77), np.empty(77)
    for j in range(77):
        ok = np.isfinite(p[:, 0, j])
        X = basis(t[ok, j], s[ok, j])
        beta = np.linalg.lstsq(X, p[ok, :, j], rcond=None)[0]
        same[:, j] = raw[:, j] + ((basis(tc[ok], sc[ok]) - X) @ beta).mean(0)
        day = p[ok, :, j].mean(1)
        z = np.stack(
            [np.ones(ok.sum()), np.maximum(12 - t[ok, j], 0), np.maximum(t[ok, j] - 16, 0)], 1
        )
        _, cold[j], hot[j] = np.linalg.lstsq(z, day, rcond=None)[0]
    same = 100 * same / same.mean(0)
    yy = a["y"].reshape(-1, 48, 77)
    wd = pd.to_datetime(a["wall"][::48]).normalize()
    m = (wd >= dates[0]) & (wd <= dates[-1]) & (a["weekday"][::48] > 4) & (a["holiday"][::48] == 0)
    end = np.where(np.isfinite(yy[m]).all(1), yy[m].mean(1), np.nan)
    weekend = 100 * np.nanmean(end, 0) / np.nanmean(y, (0, 1))
    region = [REGION.get(x.replace(" COMMISSIONING REGION", ""), "South") for x in r.region]
    f = pd.DataFrame(
        dict(
            j=range(77),
            service=service,
            trust=r.trust.to_numpy(),
            region=region,
            nhs_region=r.region.to_numpy(),
            chp=np.nan_to_num(np.asarray(a["chp"])[:77].astype(float), nan=-1),
            size=np.log(r.scale_kwh.to_numpy()),
            lat=a["coords"][:77, 0],
            lon=a["coords"][:77, 1],
            t_mean=np.nanmean(w["temperature"].to_numpy(), 0),
            weekend=weekend,
            cold=cold,
            hot=hot,
            night=raw[:10].mean(0),
            peak=raw.max(0),
            peak_time=raw.argmax(0) / 2,
        )
    )
    return f, raw, same


def design(f, names):
    cols = [np.ones(77)]
    for n in names:
        if n == "service" or n == "chp" or n == "region":
            u = f[n].unique()
            cols += [(f[n] == v).to_numpy(float) for v in u[1:]]
        elif n == "position":
            for c in ("lat", "lon"):
                cols.append(((f[c] - f[c].mean()) / f[c].std()).to_numpy())
        else:
            cols.append(((f[n] - f[n].mean()) / f[n].std()).to_numpy())
    return np.stack(cols, 1)


def rss(X, Y):
    return ((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2).sum()


def test(f, Y, controls, term):
    """Share of the between-site variance that ``term`` adds, and its trust-permutation p value."""
    Y = np.atleast_2d(Y.T).T
    total = ((Y - Y.mean(0)) ** 2).sum()
    base = rss(design(f, controls), Y)
    got = (base - rss(design(f, controls + [term]), Y)) / total
    cols = ["region"] if term == "region" else ["lat", "lon"]
    trusts = f.trust.unique()
    first = (
        f.groupby("trust")[cols].agg("first")
        if term == "region"
        else f.groupby("trust")[cols].mean()
    )
    offset = None if term == "region" else f[cols].to_numpy() - first.loc[f.trust].to_numpy()
    null = np.empty(DRAWS)
    for i in range(DRAWS):
        g = f.copy()
        v = first.loc[
            f.trust.map(dict(zip(trusts, RNG.permutation(trusts), strict=True)))
        ].to_numpy()
        g[cols] = v if term == "region" else v + offset
        null[i] = (base - rss(design(g, controls + [term]), Y)) / total
    return dict(
        share=100 * got,
        null=100 * null.mean(),
        null95=100 * np.quantile(null, 0.95),
        p=(1 + (null >= got).sum()) / (DRAWS + 1),
        explained_by_controls=100 * (1 - base / total),
    )


def km(f):
    la, lo = np.radians(f.lat.to_numpy()), np.radians(f.lon.to_numpy())
    h = (
        np.sin((la[:, None] - la) / 2) ** 2
        + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2
    )
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def main():
    f, raw, same = features()
    f.to_csv(HOME / "private/spatial_sites.csv", index=False)
    np.savez(HOME / "private/spatial_profiles.npz", raw=raw, same=same)
    print(
        "change of profile with the same weather, mean |points|",
        np.abs(same - raw).mean().round(2),
        "between-site s.d.",
        raw.std(1).mean().round(1),
        same.std(1).mean().round(1),
    )
    kinds = {
        "profile": raw.T,
        "profile, same weather": same.T,
        "weekend": f.weekend.to_numpy(),
        "cold": f.cold.to_numpy(),
        "hot": f.hot.to_numpy(),
    }
    rows = []
    for name, Y in kinds.items():
        for controls in ([], ["service", "chp", "size"]):
            for term in ("region", "position"):
                rows.append(
                    dict(
                        outcome=name,
                        controls="+".join(controls) or "none",
                        term=term,
                        **test(f, Y, controls, term),
                    )
                )
    t = pd.DataFrame(rows)
    t.to_csv(HOME / "data/spatial_tests.csv", index=False, float_format="%.5g")
    print(t.round(3).to_string())
    g = (
        f.groupby(["service", "region"])[
            ["night", "peak", "peak_time", "weekend", "cold", "hot", "t_mean"]
        ]
        .mean()
        .round(2)
    )
    print(g.assign(n=f.groupby(["service", "region"]).size()).to_string())
    d = km(f)
    X = design(f, ["service", "chp", "size"])
    adj = (same.T - X @ np.linalg.lstsq(X, same.T, rcond=None)[0]).T
    i, k = np.triu_indices(77, 1)
    trust = f.trust.to_numpy()
    pairs = pd.DataFrame(
        dict(
            km=d[i, k],
            same_trust=trust[i] == trust[k],
            same_service=f.service.to_numpy()[i] == f.service.to_numpy()[k],
            raw=np.abs(raw[:, i] - raw[:, k]).mean(0),
            same=np.abs(same[:, i] - same[:, k]).mean(0),
            adjusted=np.abs(adj[:, i] - adj[:, k]).mean(0),
        )
    )
    pairs["group"] = np.where(
        pairs.same_trust,
        "same trust",
        pd.cut(
            pairs.km, [-1, 50, 100, 200, 600], labels=["<50", "50-100", "100-200", ">200"]
        ).astype(str),
    )
    pairs.to_csv(HOME / "private/spatial_pairs.csv", index=False)
    for name, q in (("all pairs", pairs), ("same service", pairs[pairs.same_service])):
        print(name)
        print(
            q.groupby("group")[["raw", "same", "adjusted"]]
            .median()
            .round(1)
            .assign(n=q.groupby("group").size())
            .to_string()
        )


if __name__ == "__main__":
    main()
