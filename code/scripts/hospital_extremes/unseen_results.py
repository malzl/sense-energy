"""Forecasts for hospitals that the model has not seen in training, next to the same model trained with all hospitals.

Test period, temperature forecast as input, same issues, sites and lead days. Measures: CRPS, bias on the coldest and hottest
days, reaction to temperature (% of the measured reaction), exchange of the forecast for the realised temperature
(1 = correct), and the change of demand on the most extreme 5% of days of summer 2026 and winter 2010-11.
The Chronos models have never seen readings of these hospitals, so they have no second version. Intervals and paired
differences (left out minus all hospitals) resample fortnights. Models without finished runs are left out.
"""

import numpy as np
import pandas as pd
from extreme_days import CACHE, kinds
from response import ci, fit, forecasts, frame, hinge, observed, windows, within
from scenario_base import HOME, RAM, four, panel
from weather_inputs import variant

MODELS = {
    "lightgbm": "LightGBM", "lightgbm_all": "LightGBM, all hospitals", "lightgbm_trust": "LightGBM, trust left out",
    "timexer": "TimeXer, all hospitals", "timexer_trust": "TimeXer, trust left out",
    "chronos2": "Chronos-2", "base": "Chronos-3 Base", "large": "Chronos-3 Large",
}  # fmt: skip
PAIRS = {"lightgbm_trust": "lightgbm_all", "timexer_trust": "timexer"}
STORED = {"chronos2": "chronos2temperature", "base": "basetemperature", "large": "temperature"}
EVENTS = {"s2026": ("summer 2026", (6, 7, 8), 0.95), "w2010": ("winter 2010-11", (12, 1, 2), 0.05)}


def folder(m, name):
    return RAM / "runs" / f"{m}_temperature" / name


def done(m, name, n=399):
    return len(list(folder(m, name).glob("*[0-9].npz"))) >= n


def crps(a, m):
    out = np.full((len(a["anchors"]), 77, 7), np.nan)
    for i, b in enumerate(a["anchors"]):
        path = (
            CACHE / STORED[m] / str(b) / "00.npz"
            if m in STORED
            else folder(m, "issued") / f"{b}.npz"
        )
        with np.load(path) as z:
            out[i] = 100 * z["crps"][:, :336].reshape(77, 7, 48).mean(-1)
    return out


def main():
    a = panel()
    f, grp = frame(a), four(a)[frame(a)["site"]]
    kind = kinds(a)
    y = observed(a)[0]
    T = windows(a, variant("issued", a)[0])
    have = [m for m in MODELS if m in STORED or done(m, "issued")]
    print("models", have)
    p = {m: forecasts(a, m, "temperature", "issued")[0] for m in have}
    score = {m: crps(a, m) for m in have}
    w = np.random.default_rng(3).multinomial(29, np.ones(29) / 29, 1000)
    rows = []

    def add(measure, days, group, lead, value, boot):
        """value and boot: one entry per model. Adds the paired difference to the model trained with all hospitals."""
        for m in value:
            d = value[m] - value[PAIRS[m]] if m in PAIRS and PAIRS[m] in value else np.nan
            e = ci(boot[m] - boot[PAIRS[m]]) if np.isfinite(d) else (np.nan, np.nan)
            rows.append((measure, days, group, lead, MODELS[m], value[m], *ci(boot[m]), d, *e))

    def means(measure, days, group, ok, data):
        for lead in range(8):
            s = ok & ((f["lead"] == lead - 1) | (lead == 0))
            n = np.bincount(f["block"][s], minlength=29)
            if not n.sum():
                continue
            v, boot = {}, {}
            for m, x in data.items():
                t = np.bincount(f["block"][s], x[s], 29)
                v[m], boot[m] = t.sum() / n.sum(), (w @ t) / np.maximum(w @ n, 1)
            add(measure, days, group, lead, v, boot)

    good = np.isfinite(y) & np.all([np.isfinite(score[m]) & np.isfinite(p[m]) for m in have], 0)
    for group, inside in (("All sites", grp >= 0), ("Without acute CHP", grp != 1)):
        ok = good & inside
        means("crps", "all", group, ok, score)
        for k, days, months in ((-1, "coldest", (11, 12, 1, 2, 3)), (1, "hottest", (6, 7, 8))):
            s = ok & f["use"] & np.isin(f["month"], months) & (kind == k)
            means("crps", days, group, s, score)
            means("bias", days, group, s, {m: p[m] - y for m in have})
        # Reaction to temperature, in % of the measured one.
        cell = pd.factorize((f["site"] * 10_000_000 + f["code"]).ravel())[0].reshape(T.shape)
        for lead in range(8):
            s = ok & f["use"] & ((f["lead"] == lead - 1) | (lead == 0))
            c = pd.factorize(cell[s] * 10 + f["lead"][s])[0]
            Y = np.stack([y] + [p[m] for m in have], -1)[s].astype(float)
            beta, boot = fit(within(hinge(T[s]), c), within(Y, c), f["block"][s])
            for r, side in ((0, "cold"), (2, "heat")):
                add(
                    "reaction",
                    side,
                    group,
                    lead,
                    {m: 100 * beta[r, i] / beta[r, 0] for i, m in enumerate(have, 1)},
                    {m: 100 * boot[:, r, i] / boot[:, r, 0] for i, m in enumerate(have, 1)},
                )
        # Exchange of the forecast temperature for the realised one: one regression per model.
        z = {
            m: forecasts(a, m, "temperature", "realised")[0]
            for m in have
            if done(m, "realised", 195)
        }
        for season, months in (
            ("year", range(1, 13)),
            ("winter", (11, 12, 1, 2, 3)),
            ("summer", (6, 7, 8)),
        ):
            v, b = {}, {}
            for m in z:
                s = ok & f["use"] & np.isfinite(z[m]) & np.isin(f["month"], list(months))
                c = pd.factorize((f["site"] * 1000 + f["month"] * 10 + f["lead"])[s])[0]
                beta, boot = fit(
                    within((z[m] - p[m])[s].astype(float), c)[:, None],
                    within((y - p[m])[s].astype(float), c)[:, None],
                    f["block"][s],
                )
                v[m], b[m] = beta[0, 0], boot[:, 0, 0]
            add("exchange", season, group, 0, v, b)
        for name, (label, months, level) in EVENTS.items():
            T1 = windows(a, variant(name, a)[0])
            season = np.isin(f["month"], months)
            cut = np.nanquantile(
                np.where(season, T1, np.nan).transpose(1, 0, 2).reshape(77, -1), level, axis=1
            )[None, :, None]
            s = inside & season & ((cut < T1) if level > 0.5 else (cut > T1))
            e = {
                m: forecasts(a, m, "temperature", name)[0] - p[m]
                for m in have
                if len(list(folder(m, name).glob("*[0-9].npz")))
            }
            for m, x in e.items():  # the Chronos models have every third issue
                if m in STORED:
                    means("event", label, group, s & np.isfinite(x), {m: x})
            rest = {m: x for m, x in e.items() if m not in STORED}
            if rest:
                means(
                    "event",
                    label,
                    group,
                    s & np.all([np.isfinite(x) for x in rest.values()], 0),
                    rest,
                )
    t = pd.DataFrame(
        rows,
        columns=[
            "measure",
            "days",
            "group",
            "lead",
            "model",
            "value",
            "lo",
            "hi",
            "difference",
            "difference_lo",
            "difference_hi",
        ],
    )
    t.to_csv(HOME / "unseen_models.csv", index=False)
    pd.set_option("display.width", 250)
    s = t[t.lead.eq(0) & t.group.eq("All sites")]
    print(s.pivot(index="model", columns=["measure", "days"], values="value").round(2).to_string())
    print(
        s[s.difference.notna()][
            ["measure", "days", "model", "difference", "difference_lo", "difference_hi"]
        ]
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
