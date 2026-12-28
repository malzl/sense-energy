"""Does climate explain the north-south gap in heating, and do energy use and forecast errors follow air quality?

Heating degree days (base 15.5) come from ERA5, April 2024 to March 2025; NO2, PM2.5 are CAMS forecasts (0.1 degree cells),
mean over one run in every five from June 2024 to May 2025.
"""

import zipfile

import numpy as np
import pandas as pd
from estate_efficiency import EXPLORE, ci, controls, save, weights, wls, year
from rural_urban import classify
from scipy.stats import rankdata
from visit_areas import INTERIM, ROOT

e = year("2024_25")
e = e[e.latitude.notna()].reset_index(drop=True)
with np.load(INTERIM / "era5_grid_days.npz") as g:
    d = pd.DatetimeIndex(g["date"])
    m = np.asarray((d >= "2024-04-01") & (d < "2025-04-01"))
    hdd = np.maximum(15.5 - g["t_mean"][m], 0).sum(0)
    glat, glon = g["lat"].copy(), g["lon"].copy()
    e["hdd"] = hdd[
        np.abs(glat[:, None] - e.latitude.to_numpy()).argmin(0),
        np.abs(glon[:, None] - e.longitude.to_numpy()).argmin(0),
    ]
e["kind_place"] = classify(e.latitude, e.longitude).kind.to_numpy()


def cams():
    import netCDF4
    import xarray as xr

    total, n = {}, 0
    for f in sorted((ROOT / "code/data/external/weather/cams_air").glob("202[45]-*.zip")):
        if not "2024-06" <= f.name[:7] <= "2025-05":
            continue
        with zipfile.ZipFile(f) as z:
            for name in z.namelist():
                x = xr.open_dataset(
                    xr.backends.NetCDF4DataStore(netCDF4.Dataset("cams", memory=z.read(name))),
                    decode_times=False,
                )
                for v in ("no2_conc", "pm2p5_conc", "o3_conc"):
                    a = x[v]
                    dims = [k for k in a.dims if k not in ("latitude", "longitude")]
                    s = (
                        a.isel({dims[0]: slice(None, None, 5)})
                        if dims and a.sizes[dims[0]] > 20
                        else a
                    )
                    total.setdefault(v, []).append(s.mean(dims).to_numpy())
                lat, lon = x.latitude.to_numpy(), x.longitude.to_numpy()
                n += 1
    print("CAMS files", n, {k: len(v) for k, v in total.items()})
    return lat, (lon + 180) % 360 - 180, {k: np.mean(v, 0) for k, v in total.items()}


north = e.region.isin(["North East And Yorkshire", "North West"])
south = e.region.isin(["East Of England", "South East", "South West"])
print("heating degree days", e.groupby("region").hdd.mean().round(0).to_dict())
rows = []
for name, one, use in (
    ("North against south", north, north | south),
    ("London against the rest", e.london, e.london | True),
):
    ok = (use & e.heat.gt(5)).to_numpy()
    s = e[ok]
    W = weights(s.trust_code)
    z = one[ok].to_numpy(float)
    for label, X in (
        ("same type and size", controls(s)),
        ("also same heating degree days", np.c_[controls(s), np.log(s.hdd) - np.log(s.hdd).mean()]),
    ):
        rows.append(
            dict(
                comparison=name,
                metric="heat per m2 (%)",
                controls=label,
                sites=int(z.sum()),
                others=int((1 - z).sum()),
                **ci(100 * np.expm1(wls(np.c_[z, X], np.log(s.heat).to_numpy(), W))),
            )
        )
    h = np.log(s.hdd.to_numpy())
    rows.append(
        dict(
            comparison=name,
            metric="heating degree days (%)",
            controls="as observed",
            sites=int(z.sum()),
            others=int((1 - z).sum()),
            **ci(100 * np.expm1(wls(np.c_[z, np.ones(len(z))], h, W))),
        )
    )
save(rows, "efficiency_climate")

lat, lon, air = cams()
print({k: (round(float(v.min()), 1), round(float(v.max()), 1)) for k, v in air.items()})
pick = lambda la, lo, v: v[np.abs(lat[:, None] - la).argmin(0), np.abs(lon[:, None] - lo).argmin(0)]  # noqa: E731
for k in ("elec", "heat"):
    ok = e[k] > 5
    X = controls(e[ok])
    z = np.log(e.loc[ok, k])
    e.loc[ok, k + "_peer"] = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]


def spearman(a, b, trust, cover=None):
    W = weights(trust)
    a, b = rankdata(a), rankdata(b)
    if cover is not None:
        C = np.c_[np.ones(len(a)), cover]
        a = a - C @ np.linalg.lstsq(C, a, rcond=None)[0]
        b = b - C @ np.linalg.lstsq(C, b, rcond=None)[0]
    ma, mb = (W @ a) / W.sum(1), (W @ b) / W.sum(1)
    c = (W @ (a * b)) / W.sum(1) - ma * mb
    return ci(c / np.sqrt(((W @ a**2) / W.sum(1) - ma**2) * ((W @ b**2) / W.sum(1) - mb**2)))


from grid import load  # noqa: E402

r = (
    pd.read_csv(ROOT / "results/experiments/hospital_forecast_v2/roster.csv")
    .sort_values("j")
    .reset_index(drop=True)
)
xy = np.asarray(load("main")["coords"])[:77]
with np.load(EXPLORE.parent / "fig4_peaks/private/large.npz") as f:
    t = f["total"].sum(0).sum(1)
crps = np.log((t[..., 1] / t[..., 0]).ravel())
out = []
for k, v in air.items():
    s = pick(e.latitude.to_numpy(), e.longitude.to_numpy(), v)
    for col in ("elec_peer", "heat_peer"):
        ok = e[col].notna().to_numpy()
        for label, use, cover in (
            ("England", ok, None),
            ("outside London", ok & ~e.london.to_numpy(), None),
            ("within regions", ok, pd.get_dummies(e.region).to_numpy(float)[ok][:, 1:]),
        ):
            out.append(
                dict(
                    pollutant=k,
                    against=col,
                    sample=label,
                    sites=int(use.sum()),
                    **spearman(s[use], e.loc[use, col].to_numpy(), e.trust_code[use], cover),
                )
            )
    kinds = np.c_[
        r.acute.astype(float), (r.inpatient.astype(bool) & ~r.acute.astype(bool)).astype(float)
    ]
    p = pick(xy[:, 0], xy[:, 1], v)
    for label, cover in (("77 sites", None), ("77 sites, same services", kinds)):
        out.append(
            dict(
                pollutant=k,
                against="CRPS",
                sample=label,
                sites=77,
                **spearman(p, crps, r.trust.str.strip(), cover),
            )
        )
save(out, "air_correlations")
