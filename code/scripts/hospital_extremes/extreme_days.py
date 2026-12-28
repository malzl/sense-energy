"""Accuracy of all eleven methods on the hottest and coldest days of the test period, by lead day.

A 24-hour window is hot (cold) if its realised mean temperature is above the 95th (below the 5th) percentile of
the site in the estimation period. Usual windows are all others in the same months. The scores are those of the
forecast comparison, so nothing is run again. Bias is the median forecast minus the measured demand.
"""

import numpy as np
import pandas as pd
from response import DRAWS, forecasts, frame, observed, windows
from scenario_base import HOME, PRIVATE, RAM, era5, panel
from weather_inputs import variant

CACHE = RAM.parent / "sense-rolling-1018-20261221/cadence_scores"
TIMEXER = HOME.parent / "figure_agent/current/fig3_benchmark/private/scores"
READINGS = {
    "Latest reading": "cpu_latest", "Previous week": "cpu_lastweek", "Weighted mean (8 weeks)": "cpu_ewma",
    "Climatology": "cpu_climatology", "SARIMA": TIMEXER / "sarima.npz", "Kernel density": "cpu_kde",
    "LightGBM": "cpu_uni", "TimeXer": TIMEXER / "timexer_history.npz",
    "Chronos-2": "c2", "Chronos-3 Base": "base", "Chronos-3 Large": "large",
}  # fmt: skip
CALENDAR = {
    "LightGBM": "cpu_calendar", "TimeXer": TIMEXER / "timexer_calendar.npz", "Chronos-2": "chronos2flag",
    "Chronos-3 Base": "baseflag", "Chronos-3 Large": "flag",
}  # fmt: skip
TEMPERATURE = {
    "LightGBM": "cpu_control", "TimeXer": TIMEXER / "timexer_temperature.npz", "Chronos-2": "chronos2temperature",
    "Chronos-3 Base": "basetemperature", "Chronos-3 Large": "temperature",
}  # fmt: skip


MEDIAN = {
    "sarima": ("sarima", "history"),
    "timexer_history": ("timexer", "history"),
    "timexer_calendar": ("timexer", "calendar"),
    "timexer_temperature": ("timexer", "temperature"),
}


def scores(a, source):
    """CRPS and bias per issue, site and window (% of mean demand). The stored scores of SARIMA and TimeXer hold no
    median, so their bias comes from repeated runs of the same fitted models (sarima_median.py, timexer_median.py)."""
    if not isinstance(source, str):
        with np.load(source) as z:
            np.testing.assert_array_equal(z["anchors"], a["anchors"])
            c = 100 * z["crps"].reshape(-1, 77, 7, 48)
        return c.mean(-1), forecasts(a, *MEDIAN[source.stem], "issued")[0] - observed(a)[0]
    c, r = [], []
    for b in a["anchors"]:
        with np.load(CACHE / source / str(b) / "00.npz") as z:
            c.append(z["crps"].reshape(77, 7, 48).mean(-1))
            r.append(z["residual"].reshape(77, 7, 48).mean(-1))
    return 100 * np.array(c), 100 * np.array(r)


def kinds(a, limits=False):
    """-1 for cold, 1 for hot and 0 for usual windows [issue, site, lead day]."""
    full = variant("realised", a)[0]
    R = windows(a, full)
    # Percentiles of realised daily mean temperature in the estimation period, at the level of the forecasts.
    tr, te = a["split"][:2] // 48
    lo, hi = np.percentile(full[tr:te, :, 4:8].mean(-1), [5, 95], axis=0)
    kind = np.select([lo[None, :, None] > R, hi[None, :, None] < R], [-1, 1], 0)
    return (kind, lo, hi) if limits else kind


def main():
    a = panel()
    f = frame(a)
    kind, lo, hi = kinds(a, True)
    print(
        "cold below",
        lo.mean().round(1),
        "hot above",
        hi.mean().round(1),
        "windows",
        [(kind == k).sum() for k in (-1, 0, 1)],
    )
    y, _ = observed(a)
    rows = []
    months = {-1: (11, 12, 1, 2, 3), 1: (6, 7, 8)}
    for inputs, table in [
        ("readings", READINGS),
        ("calendar", CALENDAR),
        ("temperature", TEMPERATURE),
    ]:
        for name, source in table.items():
            c, r = scores(a, source)
            for k in (-1, 1):
                for special in (True, False):
                    ok = np.isfinite(c) & np.isfinite(y) & f["use"] & np.isin(f["month"], months[k])
                    ok &= (kind == k) if special else (kind == 0)
                    w = np.random.default_rng(3).multinomial(29, np.ones(29) / 29, DRAWS)
                    for lead in range(-1, 7):
                        s = ok & ((f["lead"] == lead) | (lead < 0))
                        n = np.bincount(f["block"][s], minlength=29)
                        out = []
                        for v in (c, r):
                            t = np.bincount(f["block"][s], v[s], 29)
                            boot = (w @ t) / np.maximum(w @ n, 1)
                            out += [t.sum() / n.sum(), *np.percentile(boot, [2.5, 97.5])]
                        rows.append(
                            (
                                inputs,
                                name,
                                {-1: "cold", 1: "hot"}[k],
                                special,
                                lead + 1,
                                n.sum(),
                                (n > 0).sum(),
                                *out,
                            )
                        )
    cols = [
        "inputs",
        "model",
        "event",
        "extreme",
        "lead",
        "n",
        "fortnights",
        "crps",
        "crps_lo",
        "crps_hi",
        "bias",
        "bias_lo",
        "bias_hi",
    ]
    t = pd.DataFrame(rows, columns=cols)
    t.to_csv(HOME / "extreme_days.csv", index=False)
    pd.set_option("display.width", 200)
    for v in ("crps", "bias"):
        s = t[t.lead.isin([0, 1, 4, 7])]
        print(
            v,
            s.pivot(index=["inputs", "model"], columns=["event", "extreme", "lead"], values=v)
            .round(1)
            .to_string(),
        )
    print(
        t[t.lead.eq(0) & t.model.eq("Chronos-3 Large")][
            ["inputs", "event", "extreme", "n", "fortnights"]
        ]
    )
    assert PRIVATE and era5


if __name__ == "__main__":
    main()
