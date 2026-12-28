"""Paired daily checks for the IFS weather sensitivity briefing. Aggregate output only."""

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from grid import load, PRIV, ROOT
from cadence_scores import path_for
from summarise import confidence, publish
from ifs4_native import WX4
from ifs4_report import DEST

SCORES = (
    ROOT
    / "results/experiments/clinical_review/profiles/figure_agent/current/fig3_benchmark/private/scores"
)
MODELS = [
    ("Chronos-3 Large", "flag", "temperature", "solar"),
    ("Chronos-3 Base", "baseflag", "basetemperature", "basesolar"),
    ("Chronos-2", "chronos2flag", "chronos2temperature", "chronos2solar"),
    ("LightGBM", "cpu_calendar", "cpu_control", "cpu_solar"),
    ("TimeXer", "timexer_calendar", "timexer_temperature", "timexer_solar"),
]
LEADS = ["day_" + str(i) for i in range(1, 8)] + ["week"]


@lru_cache(None)
def totals(key):
    with np.load(WX4 / "blocks" / key / "0.npz") as z:
        np.testing.assert_array_equal(z["split"], load("main")["split"])
        return z["values"]


def original(key):
    x = totals(key)
    if key.startswith("timexer_"):
        with np.load(SCORES / (key + ".npz")) as file:
            np.testing.assert_array_equal(file["anchors"], load("main")["anchors"])
            v = file["totals"][..., :2]
        y = np.concatenate([v, v.sum(2, keepdims=True)], 2)
        np.testing.assert_array_equal(y[..., 0], x[..., 0])
        return y
    assert np.isfinite(x[..., 8]).all()
    return np.stack((x[..., 0], x[..., 1] - x[..., 8]), -1)


def baseline(key, a, groups):
    if key.startswith("timexer_"):
        return totals(key)[..., :2]
    # The original block sums are local. Cache only the sums for repeat checks.
    cache = WX4 / "blocks" / ("calendar_" + key + ".npz")
    if cache.exists():
        with np.load(cache) as z:
            np.testing.assert_array_equal(z["anchors"], a["anchors"])
            np.testing.assert_array_equal(z["split"], a["split"])
            return z["values"]
    out = np.zeros((groups.max() + 1, 77, 8, 2))
    for group, b in zip(groups, a["anchors"]):
        with np.load(path_for(key, b, 0)) as z:
            np.testing.assert_array_equal(z["split"], a["split"])
            assert int(z["origin"]) == b
            v = z["crps"].reshape(77, 7, 48)
        out[group, :, :7, 0] += np.isfinite(v).sum(-1)
        out[group, :, :7, 1] += np.nansum(v, axis=-1, dtype=float)
    out[:, :, 7] = out[:, :, :7].sum(2)
    np.savez_compressed(cache, values=out, anchors=a["anchors"], split=a["split"])
    return out


def compare(ids, model, contrast, base, alt):
    np.testing.assert_array_equal(base[..., 0], alt[..., 0])
    x = base.sum(axis=0)
    y = alt.sum(axis=0)
    assert x[:, 7, 0].sum() == 9584082 and (x[..., 0] > 0).all()
    raw = 100 * x[..., 1] / x[..., 0]
    new = 100 * y[..., 1] / y[..., 0]
    diff = alt.copy()
    diff[..., 1] -= base[..., 1]
    lo, hi = 100 * confidence(ids, diff[:, :, None])[:, 0]
    return pd.DataFrame(
        dict(
            model=model,
            comparison=contrast,
            lead=LEADS,
            original=raw.mean(0),
            alternative=new.mean(0),
            change=(new - raw).mean(0),
            lower95=lo,
            upper95=hi,
            sites_improved=(new < raw).sum(0),
            sites=77,
        )
    )


def contrasts():
    """Recompute both sides of each contrast with identical block weights."""
    t, s = totals("temperature"), totals("solar")
    np.testing.assert_array_equal(t[..., 0], s[..., 0])
    w = np.random.default_rng(20261221).exponential(size=(3999, len(t)))
    w = np.vstack([np.ones(len(t)), w])

    def paired(x, d):
        counts = w @ x[:, :, d, 0]
        assert counts.min() > 0
        return 100 * ((w @ x[:, :, d, 8]) / counts).mean(1)

    rows = []
    for label, values in [
        ("temperature_switch_day7_minus_day1", paired(t, 6) - paired(t, 0)),
        ("change_in_irradiance_increment", paired(s, 7) - paired(t, 7)),
    ]:
        lo, hi = np.quantile(values[1:], [0.025, 0.975])
        rows.append(
            dict(model="Chronos-3 Large", contrast=label, change=values[0], lower95=lo, upper95=hi)
        )
    publish(pd.DataFrame(rows), DEST / "contrasts.csv")


def demand(a):
    groups = (a["anchors"] - a["anchors"][0]) // (14 * 48)
    ids = a["anchors"][0] + 14 * 48 * np.arange(groups.max() + 1)
    items = []
    for model, ref, t, s in MODELS:
        cal = baseline(ref, a, groups)
        temp = totals(t)[..., :2]
        solar = totals(s)[..., :2]
        oldtemp, oldsolar = original(t), original(s)
        for label, before, after in [
            ("calendar_to_original_temperature", cal, oldtemp),
            ("calendar_to_calibrated_temperature", cal, temp),
            ("original_to_calibrated_temperature", oldtemp, temp),
            ("original_to_calibrated_temperature_irradiance", oldsolar, solar),
            ("add_irradiance_original", oldtemp, oldsolar),
            ("add_irradiance_calibrated", temp, solar),
        ]:
            items.append(compare(ids, model, label, before, after))
        for key in [t, s]:
            if key.startswith("timexer_"):
                continue
            summary = pd.read_csv(DEST / (key + "_1440.csv"))
            paired = items[-4 if key == t else -3]
            for col, check in [
                ("change", "delta_crps_pct"),
                ("lower95", "delta_crps_lo95"),
                ("upper95", "delta_crps_hi95"),
            ]:
                np.testing.assert_allclose(paired[col], summary[check], atol=2e-6)
    items.append(
        compare(
            ids,
            MODELS[0][0],
            "original_to_calibrated_five_fields",
            original("rich"),
            totals("rich")[..., :2],
        )
    )
    items.append(
        compare(
            ids,
            MODELS[0][0],
            "add_wind_humidity_rain_calibrated",
            totals("solar")[..., :2],
            totals("rich")[..., :2],
        )
    )
    out = pd.concat(items, ignore_index=True)
    publish(out, DEST / "paired_daily.csv")
    contrasts()
    print(
        out[
            (out.lead == "week")
            & (
                (out.model == MODELS[0][0])
                | (out.comparison == "calendar_to_calibrated_temperature")
            )
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


def weather(a):
    # Point inputs are verified separately from the ensemble CRPS.
    z = np.load(WX4 / "info.npz")
    ix = z["map"][:77]
    u = a["anchors"]
    utc = (a["utc"] - a["wall"][0]) // 1_800_000_000_000
    days = (utc[u] - 16) // 48
    h = z["hours"]
    t = days[:, None] * 48 + 2 * h - utc[u, None]
    v = u[:, None] + t
    end = a["split"][-1]
    good = (t >= 0) & (t < 336) & (v >= a["split"][-2]) & (v < end)
    good &= a["clock"][v.clip(0, end - 1)] == a["clock"][u - 1, None]
    rows = []
    for field in ["temp", "sun_mean", "wind_mean", "humidity_mean", "rain_mean"]:
        with np.load(PRIV / "main_weather.npz") as ref:
            base = ref[field][days, :, 1:]
        with np.load(WX4 / "obs.npz") as obs:
            y = obs[field][days][:, ix, :]
        with np.load(WX4 / ("main_" + field + ".npz")) as alt:
            assert days.min() >= int(alt["warm"])
            mean = alt["mean"][days, :, 1:]
        raw = np.load(WX4 / (field + "_raw.npy"), mmap_mode="r")[days][:, ix].mean(-1)
        for d in range(8):
            use = good if d == 0 else good & (t // 48 == d - 1)
            rec = dict(field=field, lead=LEADS[d - 1], cases=int(use.sum()) * 77)
            for k, x in [
                ("original", base),
                ("raw_four_mean", raw),
                ("calibrated_four_mean", mean),
            ]:
                error = (x - y).transpose(0, 2, 1)[use]
                assert np.isfinite(error).all()
                rec[k + "_mae"] = np.abs(error).mean(dtype=float)
            rows.append(rec)
    df = pd.DataFrame(rows)
    print(df.query("lead=='week'").round(5).to_string(index=False), flush=True)
    publish(df, DEST / "weather_input_mae.csv")


if __name__ == "__main__":
    os.umask(0o077)
    data = load("main")
    weather(data)
    demand(data)
