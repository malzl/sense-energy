"""Results of the runs with five weather variables: how demand changes in extreme weather and in warmer climates.

Change = median forecast with the scenario weather minus median forecast with the issued weather, same model, issue and site,
in % of the mean demand of the site. 95% intervals: exponential weights on fortnights of issues (as in the comparison); none
where the days come from fewer than four fortnights.

    python rich_results.py          writes rich_changes.csv, rich_weather_errors.csv and private/rich_sites.npz
"""

import numpy as np
import pandas as pd
from response import frame, windows
from rich_weather import FIELDS, OUT
from run_rich import weather
from scenario_base import GROUPS, HOME, PRIVATE, RAM, panel

MODELS = ["regression", "lightgbm", "timexer", "chronos2", "base", "large"]
FEWEST = 4  # fortnights that an interval needs
STORE = RAM / "collected"
MONTHS = {"s": (6, 7, 8), "w": (12, 1, 2), "c": (2, 3)}
CLIMATE = {"summer": (6, 7, 8), "winter": (12, 1, 2), "year": tuple(range(1, 13))}


def get(a, model, name):
    """Mean and peak of the median forecast [issue, site, lead day], % of mean demand; CRPS where it was scored."""
    folder = RAM / "runs" / f"{model}_rich" / name
    files = {int(f.stem): f for f in folder.glob("*[0-9].npz")}
    if not files:
        return None
    STORE.mkdir(exist_ok=True, mode=0o700)
    f = STORE / f"{model}_rich_{name}.npz"
    if f.exists():
        with np.load(f) as z:
            if int(z["n"]) == len(files):
                return {k: z[k] for k in z.files if k != "n"}
    shape = len(a["anchors"]), 77, 7
    out = {k: np.full(shape, np.nan, "f") for k in ("mean", "peak", "low", "high", "crps")}
    for i, b in enumerate(a["anchors"]):
        if int(b) in files:
            with np.load(files[int(b)]) as z:
                q = 100 * z["q"].reshape(77, 7, 48, 4)
                out["mean"][i], out["peak"][i] = q[..., 1].mean(-1), q[..., 1].max(-1)
                out["low"][i], out["high"][i] = q[..., 0].mean(-1), q[..., 2].mean(-1)
                if "crps" in z.files:
                    with np.errstate(invalid="ignore"):
                        c = z["crps"].reshape(77, 7, 48)
                        n = np.isfinite(c).sum(-1)
                        out["crps"][i] = 100 * np.where(
                            n > 0, np.nansum(c, -1) / np.maximum(n, 1), np.nan
                        )
    np.savez(f, n=len(files), **out)
    return out


def scores(a, model, name):
    """CRPS of the Chronos runs by lead day [issue, site, lead day], from score_later.py; None if they were not scored."""
    f = RAM / "scores" / f"{model}_rich_{name}.npz"
    if not f.exists():
        return None
    out = np.full((len(a["anchors"]), 77, 7), np.nan)
    with np.load(f) as z:
        c = z["crps"].reshape(-1, 77, 7, 48)
        n = np.isfinite(c).sum(-1)
        out[np.searchsorted(a["anchors"], z["issues"])] = 100 * np.where(
            n > 0, np.nansum(c, -1) / np.maximum(n, 1), np.nan
        )
    return out


def weights(blocks=29, draws=2000):
    return np.random.default_rng(3).exponential(size=(draws, blocks))


def interval(v, keep, block, w):
    """Mean of v where keep, and its 95% interval over fortnights."""
    k = np.bincount(block[keep], minlength=w.shape[1])
    t = np.bincount(block[keep], v[keep], w.shape[1])
    boot = (w @ t) / np.maximum(w @ k, 1e-9)
    if (k > 0).sum() < FEWEST:  # the fortnights cannot show the uncertainty
        return t.sum() / k.sum(), np.nan, np.nan
    return t.sum() / k.sum(), *np.percentile(boot, [2.5, 97.5])


def names():
    have = {
        p.name
        for m in MODELS
        for p in (RAM / "runs").glob(f"{m}_rich/*")
        if any(p.glob("*[0-9].npz"))
    }
    return sorted(
        k for k in have - {"issued"} if not k.startswith("spell")
    )  # spell_results.py reads the spells


def main():
    a, w = panel(), weights()
    f, grp = frame(a), a["service"]
    g3 = grp[f["site"]]
    T0 = windows(a, weather("issued")["temp"])
    rows, sites = [], {}
    for name in names():
        base = name.partition("@")[0]
        event = base[:1] if base[1:2] in "12" and base[:1] in MONTHS else ""
        T1 = windows(a, weather(base)["temp"]) if (OUT / f"{base}.npz").exists() else T0
        zs = {m: (get(a, m, name), get(a, m, "issued")) for m in MODELS}
        zs = {m: z for m, z in zs.items() if z[0] is not None and z[1] is not None}
        seasons = (
            {{"s": "summer", "w": "winter", "c": "early spring"}[event]: MONTHS[event]}
            if event
            else CLIMATE
        )
        common = np.ones(T1.shape, bool)
        for z, z0 in zs.values():
            common &= np.isfinite(z["mean"] - z0["mean"])
        for season, months in seasons.items():
            inside = np.isin(f["month"], months)
            sets = {"all": inside}
            if season != "year":
                x = np.where(inside, T1, np.nan).transpose(1, 0, 2).reshape(77, -1)
                cut = np.nanquantile(x, 0.95 if season == "summer" else 0.05, axis=1)[None, :, None]
                sets["extreme"] = inside & (cut < T1 if season == "summer" else cut > T1)
            for days, keep in sets.items():
                for model, (z, z0) in zs.items():
                    for issues in ("own", "common"):
                        for outcome in ("mean", "peak"):
                            v = z[outcome] - z0[outcome]
                            ok = keep & np.isfinite(v) & (common if issues == "common" else True)
                            if outcome == "mean" and issues == "own":
                                n = ok.sum((0, 2))
                                sites[f"{model}|{name}|{season}|{days}"] = np.where(
                                    n > 0, np.where(ok, v, 0).sum((0, 2)) / np.maximum(n, 1), np.nan
                                )
                            for g in (-1, 0, 1, 2):
                                for lead in (
                                    range(8) if issues == "own" and outcome == "mean" else (0,)
                                ):
                                    k = (
                                        ok
                                        & ((g3 == g) | (g < 0))
                                        & ((f["lead"] == lead - 1) | (lead == 0))
                                    )
                                    if k.sum() >= 5:
                                        rows.append(
                                            (
                                                name,
                                                model,
                                                season,
                                                days,
                                                issues,
                                                outcome,
                                                "All sites" if g < 0 else GROUPS[g],
                                                lead,
                                                *interval(v, k, f["block"], w),
                                                (T1 - T0)[k].mean(),
                                                T1[k].mean(),
                                                k.any((1, 2)).sum(),
                                                np.unique(f["block"][k]).size,
                                            )
                                        )
    t = pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "model",
            "season",
            "days",
            "issues",
            "outcome",
            "group",
            "lead",
            "change",
            "lo",
            "hi",
            "warming",
            "temperature",
            "n_issues",
            "fortnights",
        ],
    )
    t.to_csv(HOME / "rich_changes.csv", index=False)
    np.savez(PRIVATE / "rich_sites.npz", **sites)
    pd.set_option("display.width", 250)
    s = t[t.outcome.eq("mean") & t.lead.eq(0) & t.issues.eq("own")]
    print(
        s.pivot_table(
            index=["scenario", "season", "days", "group"],
            columns="model",
            values="change",
            sort=False,
        )
        .round(1)
        .to_string()
    )

    # What the error of the weather forecast costs: CRPS with the issued and with the realised weather, same issues.
    rows = []
    for m in MODELS:
        z, z0 = get(a, m, "realised"), get(a, m, "issued")
        if (late := scores(a, m, "realised")) is not None:
            z, z0 = dict(z, crps=late), dict(z0, crps=scores(a, m, "issued"))
        if (
            z is None
            or z0 is None
            or not np.isfinite(z["crps"]).any()
            or not np.isfinite(z0["crps"]).any()
        ):
            continue
        both = np.isfinite(z["crps"] - z0["crps"])
        for g in (-1, 0, 1, 2):
            for lead in range(8):
                k = both & ((g3 == g) | (g < 0)) & ((f["lead"] == lead - 1) | (lead == 0))
                rows.append(
                    (
                        m,
                        "All sites" if g < 0 else GROUPS[g],
                        lead,
                        z0["crps"][k].mean(),
                        z["crps"][k].mean(),
                        *interval(z["crps"] - z0["crps"], k, f["block"], w),
                        k.any((1, 2)).sum(),
                    )
                )
    e = pd.DataFrame(
        rows,
        columns=[
            "model",
            "group",
            "lead",
            "crps_forecast",
            "crps_realised",
            "difference",
            "lo",
            "hi",
            "n_issues",
        ],
    )
    e.to_csv(HOME / "rich_weather_errors.csv", index=False)
    print(e[e.group.eq("All sites")].round(3).to_string())
    assert FIELDS


if __name__ == "__main__":
    main()
