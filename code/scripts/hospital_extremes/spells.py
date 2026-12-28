"""Weather of hot and cold spells for one forecast issue: does demand depend on how long a spell lasts and on the nights?

Every issue gets the same seven calendar days after it. A day has the 00, 06, 12 and 18 UTC values of a real group of days at the site:
normal   mean day of the month (all forecasts of the record, day ahead)
hot      mean of the five hottest days of summer 2026; cold: of the five coldest days of winter 2010-11 (level of the forecasts)
All five weather variables come from the same days. Day 5 after the issue is hot (or cold) in every spell, so the comparison on day 5 has
the same weather, lead time and meter history, and only the days before differ:
spell_hot1  day 5       spell_hot3  days 3-5       spell_hot5  days 1-5       days 6 and 7 are normal again (recovery)
spell_hot5cool, spell_hot5warm      temperature at 00 and 06 UTC of a normal day, or of the five warmest nights of summer 2026
spell_hot5bright, spell_hot5dull    irradiance of the brightest or darkest quarter among the hottest fifth of days
spell_normal, spell_wnormal         seven normal days (summer, winter); spell_cold1, spell_cold3, spell_cold5

    python spells.py            writes RAM/rich/spell_*.npz
"""

import numpy as np
from rich_weather import FIELDS, OUT, issued
from scenario_base import panel
from weather_inputs import months


def day(x):
    """The first full calendar day of each run: [run, site, 4]."""
    return x[:, :, 4:8].astype(float)


def pick(days, score, keep, count, top):
    """Mean profile over the chosen days of each site; all variables from the same days."""
    k = np.flatnonzero(keep & np.isfinite(score).all(1))
    order = np.argsort(score[k], axis=0)
    chosen = k[order[-count:] if top else order[:count]]
    return {f: np.stack([v[chosen[:, j], j].mean(0) for j in range(77)]) for f, v in days.items()}


def main():
    a, W = panel(), issued()
    mon = months(a, W["temp"].shape)
    first = mon[:, 5]
    lib = {f: day(W[f]) for f in FIELDS}
    normal = {
        f: np.stack([np.nanmean(lib[f][first == m], 0) for m in range(1, 13)]) for f in FIELDS
    }  # [month, site, 4]

    def event(name, use):
        with np.load(OUT / f"{name}.npz") as z:
            v = {f: day(z[f]) for f in FIELDS}
        # The event lies on the dates of the test period only.
        return v, np.isin(first, use) & (np.arange(len(first)) >= a["split"][4] // 48)

    s26, summer = event("s2026", (6, 7, 8))
    w10, winter = event("w2010", (12, 1, 2))
    hot = pick(s26, s26["temp"].mean(-1), summer, 5, True)
    cold = pick(w10, w10["temp"].mean(-1), winter, 5, False)
    night = pick(s26, s26["temp"][:, :, :2].mean(-1), summer, 5, True)["temp"][:, :2]
    # Irradiance at comparable temperature: hottest fifth of all summer days in the record and of 2026, by quarter of irradiance.
    both = {f: np.concatenate([lib[f][np.isin(first, (6, 7, 8))], s26[f][summer]]) for f in FIELDS}
    T, S = both["temp"].mean(-1), both["sun_mean"].mean(-1)
    bright, dull = np.empty((77, 4)), np.empty((77, 4))
    for j in range(77):
        ok = np.flatnonzero(np.isfinite(T[:, j]) & np.isfinite(S[:, j]))
        top = ok[np.argsort(T[ok, j])[-len(ok) // 5 :]]
        order = top[np.argsort(S[top, j])]
        n = len(order) // 4
        bright[j], dull[j] = (
            both["sun_mean"][order[-n:], j].mean(0),
            both["sun_mean"][order[:n], j].mean(0),
        )
    print(
        "hot day",
        hot["temp"].mean(0).round(1),
        "normal July",
        normal["temp"][6].mean(0).round(1),
        "warm nights",
        night.mean(0).round(1),
        "cold day",
        cold["temp"].mean(0).round(1),
        "normal January",
        normal["temp"][0].mean(0).round(1),
    )
    print(
        "irradiance on hot days: 2026",
        hot["sun_mean"].mean(0).round(0),
        "bright",
        bright.mean(0).round(0),
        "dull",
        dull.mean(0).round(0),
    )

    sets = {
        "spell_normal": {}, "spell_hot1": {5: hot}, "spell_hot3": dict.fromkeys((3, 4, 5), hot), "spell_hot5": dict.fromkeys(range(1, 6), hot),
        "spell_hot5cool": dict.fromkeys(range(1, 6), "cool"), "spell_hot5warm": dict.fromkeys(range(1, 6), "warm"),
        "spell_hot5bright": dict.fromkeys(range(1, 6), dict(hot, sun_mean=bright)), "spell_hot5dull": dict.fromkeys(range(1, 6), dict(hot, sun_mean=dull)),
        "spell_wnormal": {}, "spell_cold1": {5: cold}, "spell_cold3": dict.fromkeys((3, 4, 5), cold), "spell_cold5": dict.fromkeys(range(1, 6), cold),
    }  # fmt: skip
    runs, _, steps = W["temp"].shape
    for name, plan in sets.items():
        out = {}
        for f in FIELDS:
            z = np.empty_like(W[f])
            for s in range(steps):
                z[:, :, s] = normal[f][mon[:, s] - 1, :, s % 4]
                d, h = divmod(s, 4)
                if d in plan:
                    p = plan[d]
                    if isinstance(p, str):
                        z[:, :, s] = hot[f][:, h]
                        if f == "temp" and h < 2:
                            z[:, :, s] = (
                                normal[f][mon[:, s] - 1, :, h] if p == "cool" else night[:, h]
                            )
                    else:
                        z[:, :, s] = p[f][:, h]
            # Before the issue (16:30) and until the first midnight the issued forecast stays.
            z[:, :, :4] = W[f][:, :, :4]
            assert np.isfinite(z[-420:]).all(), (name, f)
            out[f] = z.astype("f")
        np.savez(OUT / f"{name}.npz", **out)
        i = int(a["runs"][a["anchors"][100]])
        print(name, out["temp"][i].mean(0)[4:32].reshape(7, 4).mean(1).round(1), flush=True)
    assert runs


if __name__ == "__main__":
    main()
