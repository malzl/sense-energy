"""CRPS of the Chronos-3 runs of run_paths.py, paired differences between the temperature paths and the rule of the protocol
(28 December 2026, 22:50 UTC, section C).

    python score_paths.py score MODEL NAME     writes RAM/scores/paths/<model>_<name>.npz (finished runs only)
    python score_paths.py check                same issued forecast as the stored temperature runs of the comparison?
    python score_paths.py compare              writes temperature_path_scores.csv and prints the decision

CRPS in % of the mean demand of the site: mean over issues and half-hours for each site, then over the 77 sites. 95% intervals:
exponential weights on fortnights of issues. Hottest and coldest days: highest and lowest 5% of the 24-hour windows of a site by ERA5.
"""

import sys

import numpy as np
import pandas as pd
from scenario_base import GROUPS, HOME, HOURS, RAM, panel

OUT = RAM / "scores/paths"
MODELS = ("base", "large")
PAIRS = [  # new, reference, question
    ("issued_day", "issued_6h", "issued forecast: daily means instead of six-hourly values"),
    ("issued_city", "issued_6h", "issued forecast: with the city correction"),
    ("era5_day", "era5_6h", "realised temperature: daily means instead of six-hourly values"),
    ("era5_1h", "era5_6h", "realised temperature: hourly instead of six-hourly values"),
    ("city_day", "era5_day", "realised temperature: city heat, daily means"),
    ("city_6h", "era5_6h", "realised temperature: city heat, six-hourly values"),
    ("city_1h", "era5_1h", "realised temperature: city heat, hourly values"),
    ("city_1h", "era5_6h", "realised temperature: city heat and hourly values together"),
    ("era5_6h", "issued_6h", "realised instead of forecast temperature"),
]
GATE = 0.1  # points of CRPS


def files(model, name):
    return {
        int(f.stem): f
        for f in (RAM / "runs" / f"{model}_path" / name).glob("*.npz")
        if f.stem.isdigit()
    }


def score(model, name):
    from cadence_scores import exact, score_fresh
    from daily_quantiles import observed, percent
    from grid import P

    a, have = panel(), files(model, name)
    if len(have) < len(a["anchors"]):
        print(model, name, "not finished:", len(have), "issues")
        return
    y = observed(a)[..., 1]
    crps = np.full((len(have), 77, HOURS), np.nan, "f4")
    peak = np.full((len(have), 77, 7), np.nan, "f4")
    for i, b in enumerate(a["anchors"]):
        with np.load(have[int(b)]) as z:
            q, d = z["full"].astype("f4"), percent(z["daily"])[:, :, 1].astype("f8")
        q = np.concatenate([q, q[:, -1:].repeat(384 - HOURS, axis=1)], axis=1)
        crps[i] = score_fresh(a, b, q, P)["crps"][:, :HOURS]
        for s, k in zip(*np.nonzero(np.isfinite(y[i])), strict=True):
            peak[i, s, k] = exact(d[s, k], np.asarray(P), float(y[i, s, k]), d[s, k, -1])[0]
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    np.savez(OUT / f"{model}_{name}.npz", crps=100 * crps, peak=peak)
    print(
        model,
        name,
        "CRPS",
        round(100 * float(np.nanmean(crps)), 3),
        "peak",
        round(float(np.nanmean(peak)), 3),
    )


def check():
    """The median of the six-hourly issued path against the stored run of the comparison with the same input."""
    for model in MODELS:
        new = files(model, "issued_6h")
        old = {
            int(f.stem): f
            for f in (RAM / "runs" / f"{model}_temperature/issued").glob("*.npz")
            if f.stem.isdigit()
        }
        d = []
        for b in sorted(new.keys() & old.keys()):
            with np.load(new[b]) as z, np.load(old[b]) as o:
                d.append(100 * (z["full"][..., 51].astype("f4") - o["q"][..., 1].astype("f4")))
        if d:
            d = np.abs(np.stack(d))
            print(
                model,
                len(d),
                "common issues; median differs by",
                np.nanmean(d).round(4),
                "on average, at most",
                np.nanmax(d).round(2),
                "% of mean demand",
            )
        else:
            print(model, "no common issue yet")


def difference(v, keep, block, w):
    """Mean over sites of the weighted site means of v [issue, site, ...]; estimate and interval."""
    ok = keep & np.isfinite(v)
    axes = tuple(range(2, v.ndim))
    t, k = np.where(ok, v, 0).sum(axes), ok.sum(axes)
    T, K = (
        np.stack([x[block == f].sum(0) for f in range(w.shape[1])]).astype("f8") for x in (t, k)
    )
    use = K.sum(0) > 0
    T, K = T[:, use], K[:, use]
    point = (T.sum(0) / K.sum(0)).mean()
    if (K.sum(1) > 0).sum() < 4:
        return point, np.nan, np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = np.nanmean((w @ T) / (w @ K), axis=1)
    return point, *np.percentile(boot, [2.5, 97.5])


def compare():
    a = panel()
    n = len(a["anchors"])
    block = np.arange(n) // 14
    w = np.random.default_rng(3).exponential(size=(4000, block.max() + 1))
    x = np.load(RAM / "paths/era5_1h.npy", mmap_mode="r")
    T = np.empty((n, 77, 7), "f4")
    for i, b in enumerate(a["anchors"]):
        run = a["runs"][b]
        step = a["slotutc"][b] - 48 * run + np.arange(HOURS)
        T[i] = np.asarray(x[run][:, step]).reshape(77, 7, 48).mean(-1)
    flat = T.transpose(1, 0, 2).reshape(77, -1)
    low, high = (np.nanpercentile(flat, p, axis=1)[None, :, None] for p in (5, 95))
    scopes = {
        "all days": np.ones(T.shape, bool),
        "hottest 5% of days": high < T,
        "coldest 5% of days": low > T,
    }
    scopes |= {
        g: np.broadcast_to((a["service"] == k)[None, :, None], T.shape)
        for k, g in enumerate(GROUPS)
    }
    rows, z = [], {}
    for model in MODELS:
        for f in OUT.glob(f"{model}_*.npz"):
            with np.load(f) as o:
                z[model, f.stem[len(model) + 1 :]] = o["crps"].reshape(n, 77, 7, 48), o["peak"]
        for new, ref, question in PAIRS:
            if (model, new) not in z or (model, ref) not in z:
                continue
            for q, outcome in enumerate(("half-hourly demand", "daily peak")):
                v, r = z[model, new][q], z[model, ref][q]
                for scope, keep in scopes.items():
                    k = keep[..., None] if q == 0 else keep
                    base = difference(r, k & np.isfinite(v), block, w[:1])[0]
                    rows.append(
                        (
                            model,
                            question,
                            new,
                            ref,
                            outcome,
                            scope,
                            base,
                            *difference(v - r, k, block, w),
                        )
                    )
    t = pd.DataFrame(
        rows,
        columns=[
            "model",
            "question",
            "new",
            "reference",
            "outcome",
            "days",
            "crps",
            "change",
            "lo",
            "hi",
        ],
    )
    t.to_csv(HOME / "temperature_path_scores.csv", index=False)
    m = t[t.outcome.eq("half-hourly demand") & t.days.eq("all days")]
    print(
        t[t.days.isin(["all days", "hottest 5% of days"])]
        .round(3)
        .drop(columns="question")
        .to_string(index=False)
    )
    first = m[m.new.eq("issued_city") & m.hi.lt(0)]
    second = m[m.new.eq("city_1h") & m.reference.eq("era5_6h") & m.change.lt(-GATE)]
    done = len(m[m.new.eq("issued_city")]) + len(m[m.new.eq("city_1h") & m.reference.eq("era5_6h")])
    print(
        "tests available",
        done,
        "of 4 | city correction helps:",
        list(first.model),
        "| perfect local hourly weather helps:",
        list(second.model),
    )
    print(
        "RULE:",
        "run the full comparison with city temperature"
        if len(first) + len(second)
        else "comparison stays as it is"
        if done == 4
        else "open",
    )


if __name__ == "__main__":
    word = sys.argv[1]
    if word == "score":
        score(*sys.argv[2:4])
    else:
        {"check": check, "compare": compare}[word]()
