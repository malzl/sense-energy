"""As-of features. Index u is the first unobserved half hour, t is the target."""

import numpy as np
import pandas as pd
from grid import HALF, load


def spatial(a):
    lat, lon = np.deg2rad(a["coords"].T)
    dist = np.hypot((lat[:, None] - lat) * 6371, (lon[:, None] - lon) * 6371 * np.cos(lat.mean()))
    n = len(dist)
    # Simple kriging with fixed Matérn 3/2 covariance, standardized innovations.
    x = np.sqrt(3) * dist / 60
    cov = (1 + x) * np.exp(-x)
    rng = np.random.default_rng(108)
    weights = {}
    tr, te = a["split"][:2]
    h = a["hist"]
    corr = np.corrcoef((h[tr:te] - h[tr - 336 : te - 336]).T)
    for k in [
        "near",
        "krige",
        "outside",
        "placebo",
        "peer",
        "province",
        "class",
        "corr",
        "trust",
        "pooled",
    ]:
        w = np.zeros_like(dist)
        for i in range(n):
            sel = np.arange(n) != i
            if k in ["outside", "placebo"]:
                sel &= a["trust"] != a["trust"][i]
            if k in ["peer", "province", "class", "trust"]:
                key = dict(
                    peer="cluster", province="region", **{"class": "service"}, trust="trust"
                )[k]
                sel &= a[key] == a[key][i]
            ix = np.flatnonzero(sel)
            ix = ix[np.argsort(dist[i, ix])]
            if k == "corr":
                ix = ix[np.argsort(-corr[i, ix])[:4]]
            if k == "near":
                ix = ix[:4]
            if k in ["krige", "outside", "placebo"]:
                ix = ix[:8]
                wt = np.linalg.solve(cov[np.ix_(ix, ix)] + np.eye(len(ix)) * 0.35, cov[ix, i])
                if k == "placebo":
                    ix = rng.choice(np.flatnonzero(sel), size=len(ix), replace=False)
                w[i, ix] = wt
            elif len(ix):
                w[i, ix] = 1 / len(ix)
        assert not np.any(w.diagonal())
        if k in ["outside", "placebo"]:
            assert not np.any(w[a["trust"][:, None] == a["trust"]])
        weights[k] = w.astype("f")
    return weights


def prepare_inputs(a, visit=False):
    from verify import prepare

    prepare(a)
    if not visit:
        from estate_patterns import observed

        est = observed()
        a["area"] = est.floor_m2.to_numpy("f")
        a["chp"] = est.chp.map({"Unknown": -1, "Reported units": 1, "Reported zero": 0}).to_numpy(
            "f"
        )
    a["w"] = load("tigge_v" if visit else "tigge")
    a["ifs"] = load("ifs_v" if visit else "ifs")
    a["loc"] = {} if visit else load("local")
    a["wt"] = spatial(a)
    t = a["w"]["temp"]
    # Previous 00 UTC run's 24,30,36,42h temperature. Diagnostic regimes only.
    T = np.roll(t[:, :, 4:8].mean(2), 1, axis=0)
    T[0] = np.nan
    i, j = a["split"][:2] // 48
    lo, hi = np.nanquantile(T[i:j], [0.1, 0.9], axis=0)
    a["regime"] = np.where(np.isfinite(T), np.where(lo > T, 15, np.where(hi < T, 17, 16)), -1)
    a["clim"] = np.nan_to_num(
        pd.DataFrame(T).rolling(365, min_periods=1).mean().to_numpy(), nan=10.0
    )
    a["utcslot"] = ((a["utc"] - a["wall"][0]) // HALF).astype(int)
    a["run"] = (a["utcslot"] - 16) // 48
    # Calendar-only temperature placebo: prior year, smoothed +/-15 days.
    a["typical"] = (
        pd.DataFrame(T).rolling(31, center=True, min_periods=1).mean().shift(365).to_numpy("f")
    )
    a["recent"] = pd.DataFrame(a["y"]).ffill().fillna(0).to_numpy("f")
    h = a["hist"]
    a["week"] = pd.DataFrame(h).rolling(336).mean().shift(1).to_numpy("f").clip(min=0.01)
    a["lastday"] = pd.DataFrame(h).rolling(48).mean().shift(1).to_numpy("f")
    a["mean6"] = pd.DataFrame(h).rolling(12).mean().shift(1).to_numpy("f")
    innovations = (h - np.roll(h, 336, axis=0)) / np.roll(a["week"], -1, axis=0)
    a["innov"] = np.clip(pd.DataFrame(innovations).rolling(6).mean().shift(1).to_numpy("f"), -3, 3)
    a["adj"] = {k: a["innov"] @ w.T for k, w in a["wt"].items()}
    tr, te = a["split"][:2]
    a["slotweek"] = a["weekday"].astype(int) * 48 + a["slot"]
    a["means"] = np.array(
        [np.nanmean(a["y"][tr:te][a["slotweek"][tr:te] == k], 0) for k in range(336)]
    )
    a["ar"] = {}
    for period in [48, 336]:
        delta = h[tr:te] - h[tr - period : te - period]
        a["ar"][period] = np.clip(
            (delta[:-1] * delta[1:]).sum(0) / (delta[:-1] ** 2).sum(0).clip(min=0.01), -0.999, 0.999
        )
    return a


def weather(a, group, u, j, t):
    """Features from one run. Never substitute newer vintages for an old issue."""
    run = a["run"][u]
    step = a["utcslot"][t] - 48 * run
    assert (step >= 16).all() and (a["utcslot"][u] - 48 * run < 64).all()

    def get(k, ifs=False, acc=False):
        z = (a["ifs"] if ifs else a["w"])[k]
        left = step // 12
        r = (step + 11) // 12
        valid = r < z.shape[-1]
        q = z[run, j, np.minimum(r, z.shape[-1] - 1)]
        if not acc:
            p = z[run, j, np.minimum(left, z.shape[-1] - 1)]
            q = p + (q - p) * (step % 12) / 12
        return np.where(valid, q, np.nan)

    f = {}
    if group == "normal":
        return {"typical": a["typical"][t // 48, j]}
    temp = get("temp")
    f["temperature"] = temp
    if group in ["control", "visit", "visits", "stale", "temperature"]:
        return f
    if group in ["deg", "weather", "full", "combined"]:
        f.update(hdd=np.maximum(15.5 - temp, 0), cdd=np.maximum(temp - 18, 0))
        f["anomaly"] = temp - a["typical"][t // 48, j]
    if group in ["solar", "full", "combined", "ifs"]:
        f["sun"] = get("sun_mean", True, True)
        f["sun_sd"] = get("sun_sd", True, True)
        lat = np.deg2rad(a["coords"][j, 0])
        decl = 0.409 * np.sin(2 * np.pi * a["year"][t] / 365 - 1.39)
        angle = np.pi * ((a["utcslot"][t] % 48) / 24 - 1)
        cos = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(angle)
        f["sun_index"] = f["sun"] / np.maximum(100, 1361 * cos)
    if group in ["net", "weather", "full", "combined"]:
        f["shortwave_net"] = get("net", acc=True)
        f["cloud"] = get("cloud")
    if group in ["wind", "humidity", "precip", "lags", "weather", "full", "combined"]:
        if group not in ["humidity", "precip", "lags"]:
            f["wind"] = get("wind")
        if group not in ["wind", "precip"]:
            f["humidity"] = get("humidity")
        if group not in ["wind", "humidity"]:
            f["rain"] = get("rain", acc=True)
            f["snow"] = get("snow", acc=True)
        if group in ["lags", "weather", "full", "combined"]:
            for name in ["rain", "snow", "humidity"]:
                for lag in [1, 2, 3]:
                    f[f"{name}_{lag}d"] = a["w"][name][run - lag, j, 4:8].mean(1)
    if group in ["ensemble", "full", "combined", "ifs"]:
        for name in ["temp", "wind", "humidity", "rain"]:
            for what in ["mean", "sd"]:
                f[name + "_" + what] = get(name + "_" + what, group == "ifs", name == "rain")
    if group in ["air", "pollen", "traffic", "beds", "combined", "joint"]:
        for key, z in a["loc"].items():
            subset = (
                "traffic"
                if key == "vehicles"
                else "beds"
                if key in ["available", "occupied_fraction"]
                else "pollen"
                if key in ["grass", "birch"]
                else "air"
            )
            # The nonspatial joint comparison keeps the temperature baseline.
            # Release times for the two- and seven-day road counts are unverified.
            if group == "joint":
                if subset not in ("air", "pollen", "beds"):
                    continue
            elif group not in [subset, "combined"]:
                continue
            if subset in ["air", "pollen"]:
                # Use daily CAMS output only after 16:30 local on the preceding day.
                day = np.minimum(t // 48, (u - 33) // 48 + 1)
                f[key] = z[day, j]
                f[key + "_1d"] = z[day - 1, j]
            elif subset == "traffic":
                f[key] = z[u // 48 - 2, j]
                f[key + "_week"] = z[u // 48 - 7, j]
            else:
                f[key] = z[u // 48, j]
    return f


def visit_days(u, t, stale=False):
    """Assume each complete local visit total arrives at 16:30 the following day."""
    release = (u - 33) // 48
    shift = 7 * int(stale)
    latest = release - 1 - shift
    weekday = t // 48 - 7 * (1 + (t // 48 - release) // 7) - shift
    assert (latest - 7 >= 0).all() and (weekday <= latest).all()
    assert ((latest + 1 + shift) * 48 + 33 <= u).all()
    return latest, weekday


def design(a, u, j, t, arm, weeks=0):
    h = a["hist"]
    lead = t - u
    sc = a["week"][u, j]
    hq = t - 336 * (1 + lead // 336)
    assert (hq < u).all()
    f = {
        "latest": h[u - 1, j] / sc,
        "last_hour": h[u - 2, j] / sc,
        "previous_day": h[t - 48 * (lead // 48 + 1), j] / sc,
        "last6h": a["mean6"][u, j] / sc,
        "last24h": a["lastday"][u, j] / sc,
        "week": h[hq, j] / sc,
        "innovation": a["innov"][u, j],
        "level": sc,
        "lead": lead,
    }
    for lag in [1, 2, 3, 5, 7, 11, 23, 51]:
        if not weeks or lag < weeks:
            ix = hq - 336 * lag
            start = np.maximum(0, u - (weeks or 52) * 336)
            present = (ix >= start) & (ix < u)
            values = np.full(len(ix), np.nan, "f")
            values[present] = h[ix[present], j[present]] / sc[present]
            f["wk" + str(lag + 1)] = values
    if arm != "uni":
        f.update(slot=a["slot"][t], weekday=a["weekday"][t], season=a["month"][t])
    if arm not in ["uni", "time"]:
        f.update(
            holiday=a["holiday"][t],
            distance=a["proximity"][t].clip(max=4),
            previous=a["holiday"][hq],
        )
    if arm in ["type", "estate"]:
        f["type"] = a["service"][j]
        if arm == "estate":
            f.update(chp=a["chp"][j], area=a["area"][j])
    if arm not in ["uni", "time", "calendar", "type", "estate", "netonly"]:
        f.update(weather(a, arm, u, j, t))
    if arm in ["visits", "stale"]:
        v = a["visits"]
        d, w = visit_days(u, t, arm == "stale")
        f.update(visits=v[d, j], lag7=v[w, j], change=v[d, j] - v[d - 7, j])
    if arm in a["adj"] or arm == "combined":
        for key in ["near", "outside", "trust", "corr"] if arm == "combined" else [arm]:
            f[key] = a["adj"][key][u, j]
    if arm in ["krigewx", "outsidewx", "placebowx"]:
        key = {"krigewx": "krige", "outsidewx": "outside", "placebowx": "placebo"}[arm]
        if "wx_" + key not in a:
            a["wx_" + key] = np.einsum("ij,djs->dis", a["wt"][key], a["w"]["temp"], optimize=True)
        step = (a["utcslot"][t] - 48 * a["run"][u] + 11) // 12
        last_step = a["wx_" + key].shape[-1] - 1
        f[key + "_wx"] = np.where(
            step <= last_step, a["wx_" + key][a["run"][u], j, np.minimum(last_step, step)], np.nan
        )
        f["peer"] = a["adj"][key][u, j]
    return f
