"""Replay two-hour battery dispatch from archived NHS half-hourly forecasts on CPU.

Run from the project root:
    .venv/bin/python code/scripts/research_scope/intraday_battery.py --output /tmp/intraday_battery

Battery power is fixed once per site at 20% of its observed 2023 mean kW.
It stores two hours of rated power, begins each sampled day full and has 85%
round-trip efficiency on charging. The setpoint mode commits actions at each issue.
The load-following mode sets a ceiling at each issue and lets a local inverter
defend it against demand; interval-average data approximate ideal tracking.
A no-export limiter may curtail discharge. Only earlier blocks enter replans.
At a replan, the realised peak so far is a floor on the new target. Beyond the
next two hours every online policy uses the original day-ahead forecast.
"""

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

TZ = "Europe/London"
EFF = 0.85
POLICIES = ("fixed", "replan", "last_value", "direct")
INPUT = "code/reports/forecast_record/forecasts_intraday_correction.parquet"


@njit
def ceiling(forecast, power, capacity, start_soc):
    hi = max(0.0, np.max(forecast))
    lo = max(0.0, hi - power)
    for _ in range(28):
        mid = (lo + hi) / 2
        energy = start_soc
        feasible = True
        for t in range(len(forecast)):
            delta = forecast[t] - mid
            if delta > power + 1e-10 or delta * 0.5 > energy + 1e-10:
                feasible = False
                break
            if delta > 0:
                energy -= delta * 0.5
            else:
                energy = min(capacity, energy + min(power, -delta) * 0.5 * EFF)
        if feasible:
            hi = mid
        else:
            lo = mid
    return hi


@njit
def plan_actions(load, target, power, capacity, energy):
    """Positive action means discharge. Follow the ceiling against the supplied load."""
    actions = np.empty(len(load))
    for i in range(len(load)):
        delta = load[i] - target
        if delta >= 0:
            actions[i] = min(delta, power, energy * 2)
            energy -= 0.5 * actions[i]
        else:
            actions[i] = -min(-delta, power, (capacity - energy) * 2 / EFF)
            energy -= 0.5 * actions[i] * EFF
    return actions


@njit
def meter_block(demand, actions, capacity, energy, peak):
    for i in range(len(actions)):
        if actions[i] >= 0:
            discharge = min(actions[i], demand[i], energy * 2)
            net = demand[i] - discharge
            energy -= 0.5 * discharge
        else:
            charge = min(-actions[i], (capacity - energy) * 2 / EFF)
            net = demand[i] + charge
            energy += 0.5 * EFF * charge
        peak = max(peak, net)
    return energy, peak


@njit
def replay(actual, ahead, direct, previous, powers, local_tracking):
    n = len(powers)
    cuts = np.empty((n, 5))
    for i in range(n):
        p = powers[i]
        e = 2 * p
        raw_peak = np.max(actual[i])
        perfect = ceiling(actual[i], p, e, e)
        cuts[i, 0] = raw_peak - perfect
        fixed_target = ceiling(ahead[i], p, e, e)
        fixed_load = actual[i] if local_tracking else ahead[i]
        actions = plan_actions(fixed_load, fixed_target, p, e, e)
        _, peak = meter_block(actual[i], actions, e, e, 0.0)
        cuts[i, 1] = raw_peak - peak
        for policy in range(3):
            energy = e
            peak = 0.0
            for t in range(0, 48, 4):
                future = ahead[i, t:].copy()
                if policy == 1:
                    future[:4] = previous[i, t // 4]
                if policy == 2:
                    future[:4] = direct[i, t : t + 4]
                target = max(peak, ceiling(future, p, e, energy))
                block_load = actual[i, t : t + 4] if local_tracking else future[:4]
                actions = plan_actions(block_load, target, p, e, energy)
                energy, peak = meter_block(actual[i, t : t + 4], actions, e, energy, peak)
            cuts[i, 2 + policy] = raw_peak - peak
    return cuts


def load_cases(root, forecast_path=None):
    base = root / "code/data/processed/elec/site"
    wide = pd.read_parquet(base / "wide_raw.parquet")
    imp = pd.read_parquet(base / "wide_imputed.parquet")
    wide.index = pd.to_datetime(wide.index, utc=True)
    imp.index = pd.to_datetime(imp.index, utc=True)
    d = pd.read_parquet(
        forecast_path or root / INPUT,
        columns=["site_code", "target", "step", "y", "day_ahead", "direct"],
    )
    d["target"] = pd.to_datetime(d["target"], utc=True)
    local = d["target"].dt.tz_convert(TZ)
    d["day"] = local.dt.tz_localize(None).dt.normalize()
    d["slot"] = local.dt.hour * 2 + local.dt.minute // 30
    midnights = pd.date_range(d["day"].min(), d["day"].max() + timedelta(days=1), tz=TZ)
    elapsed_seconds = np.diff(midnights.as_unit("s").asi8)
    normal_days = midnights[:-1].tz_localize(None)[elapsed_seconds == 86400]
    d = d[(d["day"] >= "2024-01-01") & d["day"].isin(normal_days)].copy()

    # Size hardware before evaluation. Covered days must have all 48 local
    # slots, all truth and forecast values, and correct issue leads. Exclude DST.
    hist = wide[wide.index.tz_convert(TZ).year == 2023]
    powers = 0.2 * (2 * hist).mean().where(hist.notna().mean() >= 0.8)
    d = d[d["site_code"].isin(powers[powers > 0].index)]
    group = ["site_code", "day"]
    n = d.groupby(group, observed=True)["target"].transform("size")
    valid_step = ((d["slot"] % 4 + 1) == d["step"]) & (d["y"] >= 0)
    valid_step &= np.isfinite(d[["y", "day_ahead", "direct"]]).all(axis=1)
    correct = valid_step.groupby([d[c] for c in group], observed=True).transform("all")
    slots = d.groupby(group, observed=True)["slot"].transform("nunique")
    d = d[(n == 48) & (slots == 48) & correct].sort_values(group + ["slot"])
    key = d.iloc[::48][group + ["target"]].reset_index(drop=True)
    codes = list(wide.columns)
    sites = pd.Index(codes).get_indexer(key["site_code"])
    pos = wide.index.get_indexer(key["target"])
    assert np.all(pos >= 42 * 48 + 16) and np.all(pos + 47 < len(wide))
    raw = wide.to_numpy()
    actual = raw[pos[:, None] + np.arange(48), sites[:, None]]
    assert np.allclose(actual, d["y"].to_numpy().reshape(-1, 48), rtol=2e-6, atol=1e-6)
    previous = raw[pos[:, None] + np.arange(0, 48, 4) - 1, sites[:, None]]
    # Complete prior history is a separate sensitivity. This also excludes
    # changes in site totals when an individual component meter was imputed.
    same = np.isfinite(raw) & np.isclose(
        raw, imp.reindex(index=wide.index, columns=codes).to_numpy(), atol=1e-6, rtol=1e-7
    )
    fail = np.vstack(
        [np.zeros(len(codes), dtype=np.int32), np.cumsum(~same, axis=0, dtype=np.int32)]
    )
    # Start before the day-ahead issue context. End after the last intraday issue.
    key["clean"] = fail[pos + 48, sites] == fail[pos - (42 * 48 + 16), sites]
    observed = np.vstack(
        [np.zeros(len(codes), dtype=np.int32), np.cumsum(np.isfinite(raw), axis=0, dtype=np.int32)]
    )
    history = observed[pos - 16, sites] - observed[pos - 16 - 42 * 48, sites]
    keep = (
        (history >= 0.8 * 42 * 48) & np.isfinite(previous).all(axis=1) & (previous >= 0).all(axis=1)
    )
    plant = pd.read_csv(root / "code/reports/chp_dispatch/classification.csv")["site_code"]
    key["plant"] = key["site_code"].isin(plant)

    def forecast(col):
        return np.maximum(0, 2 * d[col].to_numpy(dtype=np.float64).reshape(-1, 48)[keep])

    return (
        key.loc[keep, group + ["clean", "plant"]].reset_index(drop=True),
        2 * actual[keep],
        forecast("day_ahead"),
        forecast("direct"),
        2 * previous[keep],
        key["site_code"].map(powers).to_numpy()[keep],
    )


def summarize(cases):
    """95% paired cluster bootstraps for direct minus the replan-only policy."""
    rows = []
    for label, mask in {
        "all": np.ones(len(cases), dtype=bool),
        "clean history": cases["clean"],
        "CHP": cases["plant"],
        "other": ~cases["plant"],
        "2024": cases.day.dt.year == 2024,
        "2025": cases.day.dt.year == 2025,
        "2026 (partial)": cases.day.dt.year == 2026,
    }.items():
        g = cases[mask].copy()
        for name, base in [
            ("fixed", "fixed"),
            ("replan", "fixed"),
            ("last_value", "replan"),
            ("direct", "replan"),
            ("direct", "last_value"),
            ("direct", "fixed"),
        ]:
            row = dict(
                sample=label,
                policy=name,
                versus=base,
                sites=g.site_code.nunique(),
                days=g.day.nunique(),
                site_days=len(g),
                start=str(g.day.min().date()),
                end=str(g.day.max().date()),
            )
            row["captured_pct"] = 100 * g[name].sum() / g.perfect.sum()
            row["delta_pts"] = 100 * (g[name] - g[base]).sum() / g.perfect.sum()
            row["peak_reduction_pct"] = 100 * g[name].sum() / g.raw_peak.sum()
            row["peak_increased_share"] = (g[name] < -1e-6).mean()
            for tag, clusters in [("site", g.site_code), ("week", g.day.dt.to_period("W"))]:
                sums = (
                    g.assign(diff=g[name] - g[base])
                    .groupby(clusters)[["perfect", "diff"]]
                    .sum()
                    .to_numpy()
                )
                rng = np.random.default_rng(19942)
                sampled = rng.integers(0, len(sums), size=(2000, len(sums)))
                totals = sums[sampled].sum(axis=1)
                row[tag + "_lo"], row[tag + "_hi"] = np.quantile(
                    100 * totals[:, 1] / totals[:, 0], [0.025, 0.975]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path)
    args = parser.parse_args()
    key, actual, ahead, direct, previous, powers = load_cases(args.root, args.forecasts)
    frames = []
    for mode in ("setpoints", "local_tracking"):
        tracking = mode == "local_tracking"
        cuts = replay(actual, ahead, direct, previous, powers, tracking)
        assert np.all(cuts[:, 1:] <= cuts[:, :1] + 1e-4), "oracle bound violated"
        # A perfect forecast with feasible nonnegative load must attain the oracle.
        idx = np.arange(min(40, len(actual)))
        truth = replay(actual[idx], actual[idx], actual[idx], previous[idx], powers[idx], tracking)
        assert np.allclose(truth[:, [1, 2, 4]], truth[:, :1], atol=2e-5)
        cases = key.assign(raw_peak=actual.max(axis=1), perfect=cuts[:, 0])
        for j, name in enumerate(POLICIES):
            cases[name] = cuts[:, j + 1]
        frames.append(summarize(cases).assign(dispatch=mode))
    result = pd.concat(frames, ignore_index=True)
    args.output.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output / "intraday_battery_summary.csv", index=False)
    print(result[result["sample"].isin(["all", "clean history"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
