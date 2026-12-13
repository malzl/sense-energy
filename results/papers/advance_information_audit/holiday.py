"""Recompute the holiday estimates and test transfer across trusts and time."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "experiments/hospital_forecast_v2"
TAU = np.array([0.05, 0.10, 0.25, 0.5, 0.75, 0.9, 0.95])
Q7 = [0, 1, 3, 6, 9, 11, 12]


def score(x):
    """Mean over dates. Resample whole periods, preserving their date counts."""
    by_day = x.groupby(["period", "day"]).v.mean().dropna()
    by_period = by_day.groupby("period").agg(["sum", "size"])
    n = len(by_period)
    draw = np.random.default_rng(413).integers(n, size=(3999, n))
    total, size = by_period.to_numpy()[draw].sum(axis=1).T
    lo, hi = np.quantile(total / size, [0.025, 0.975])
    good = (by_period["sum"] < 0).sum()
    k = min(good, n - good)
    p = min(1.0, sum(math.comb(n, r) for r in range(k + 1)) * 2 / 2**n)
    return dict(
        cases=x.v.count(),
        dates=len(by_day),
        improved_dates=(by_day < 0).sum(),
        periods=n,
        improved_periods=good,
        mean=by_day.mean(),
        low=lo,
        high=hi,
        sign_p=p,
    )


def transfer(x, restrict):
    """Trust held out from every fit, with or without a temporal restriction."""
    ans = []
    for trust in sorted(x.trust.unique()):
        train = x.trust.ne(trust)
        test = ~train
        if restrict == "early_to_late":
            train &= x.split.eq("confirm")
            test &= x.split.eq("dev")
        if restrict == "expanding":
            test &= x.day.ge("2024-01-01")
        te = x[test].copy()
        for d, g in te.groupby("day"):
            sel = train.copy()
            if restrict == "expanding":
                sel &= (
                    x.day.to_numpy(dtype="datetime64[D]")
                    < np.datetime64(d, "D") - np.timedelta64(1, "D")
                ) & x.period.ne(g.period.iloc[0])
            tr = x[sel]
            b, m = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr.contrast], tr.gain, rcond=None)[0]
            pred = b + m * g.contrast
            ans.append(
                g.assign(
                    mse_const=(g.gain - tr.gain.mean()) ** 2,
                    mse_week=(g.gain - pred) ** 2,
                    gain_switch=np.where(pred > 0, g.gain, 0),
                )
            )
    z = pd.concat(ans)
    errors = z.groupby("trust")[["mse_const", "mse_week"]].mean()
    return dict(
        fit=restrict,
        cases=len(z),
        dates=z.day.nunique(),
        periods=z.period.nunique(),
        trusts=len(errors),
        better_trusts=(errors.mse_week < errors.mse_const).sum(),
        **errors.mean().to_dict(),
        mse_reduction_pct=100 * (1 - errors.mse_week.mean() / errors.mse_const.mean()),
        **z.groupby("day")[["gain", "gain_switch"]].mean().mean().to_dict(),
    )


def main():
    a = dict(np.load(D / "panel.npz"))
    r = pd.read_csv(D / "roster.csv").set_index("j")
    ev = pd.read_parquet(D / "inputs/events.parquet")
    c = ev[ev.group.eq("holiday") & ev.observed.gt(0)].copy()
    js = c.j.to_numpy()
    c["trust"] = c.j.map(r.trust)
    t = c["first"].to_numpy()[:, None] + np.arange(48)
    obs = a["y"][t, js[:, None]].astype(float)
    assert np.array_equal(np.isfinite(obs).sum(1), c.observed)
    scale = r.scale_kwh.loc[js].to_numpy()
    lag, weekend, flag = [], [], []
    for row in c.itertuples():
        end = row.last + 1
        section = slice(max(0, end - 12 * 336), end)
        y = a["y"][section, row.j].astype(float)
        lag.append(np.nanmean(y))
        included = (
            (a["slot"][section] >= 16)
            & (a["slot"][section] < 36)
            & (a["holiday"][section] == 0)
            & np.isfinite(y)
        )
        we = y[included & (a["weekday"][section] >= 5)]
        wd = y[included & (a["weekday"][section] < 5)]
        weekend.append(1 - we.mean() / wd.mean() if len(we) >= 40 and len(wd) >= 100 else np.nan)
        flag.append(a["holiday"][end - min(row.history, 32768) : end].sum())
    c["contrast"] = weekend
    c["prior"] = np.array(flag) > 0
    assert np.all(np.array(lag) > 0)
    for n in ("none", "flag", "flag14"):
        q = np.load(D / f"forecasts/events_d01/large_c32768_{n}.npy", mmap_mode="r")[c.index]
        diff = obs[:, :, None] - q[:, :, Q7]
        pin = 2 * np.maximum(TAU * diff, (TAU - 1) * diff)
        c[n] = np.nanmean(pin, axis=(1, 2))
        c[n + "_bias"] = 100 * np.nanmean(-diff[:, :, 3], axis=1) / scale
    c["gain"] = 100 * (c.none - c.flag) / scale
    c["past_gain"] = 100 * (c.none - c.flag) / lag
    c["guard"] = c.gain.where(c.prior, 0.0)
    c["mask_cost"] = 100 * (c.flag14 - c.flag) / scale
    c["marginal"] = 100 * c.none / scale
    c["marked"] = 100 * c.flag / scale
    early = c.split.eq("confirm")
    full = c.history.ge(32768)
    assert early.sum() == 1625 and (early & full).sum() == 515
    runs = []
    for tag, sel in [
        ("early", early),
        ("late", ~early),
        ("all", c.day.notna()),
        ("early_complete_context", early & full),
        ("early_after_model_cutoff", early & (c.day > "2025-01-15")),
        ("early_after_scale_period", early & (c.day > "2025-03-30")),
        ("early_before_scale_period", early & (c.day < "2023-06-01")),
        ("early_drop_easter", early & ~c.period.str.startswith("easter")),
        ("early_drop_winter", early & ~c.period.str.startswith("christmas")),
        ("early_equal_period", early),
        ("early_active_proof", early & c.prior),
    ]:
        for field in ("gain", "past_gain", "guard"):
            sub = c[sel].copy()
            sub["v"] = -sub[field]
            if tag == "early_equal_period":
                sub = (
                    sub.groupby(["period", "day"], as_index=False)
                    .v.mean()
                    .groupby("period", as_index=False)
                    .v.mean()
                )
                sub["day"] = sub.period
            runs.append(dict(sample=tag, contrast=field, **score(sub)))
    tab = pd.DataFrame(runs)
    assert abs(tab.iloc[0]["mean"] + 6.562414817563353) < 1e-6
    tab.to_csv(HERE / "holiday_sensitivity.csv", index=False)
    print(tab.iloc[:5].round(4).to_string(index=False))
    out = (
        c.groupby(["day", "period", "split"])
        .agg(
            cases=("gain", "size"),
            supported=("prior", "sum"),
            history=("marginal", "mean"),
            calendar=("marked", "mean"),
            gain=("gain", "mean"),
            mask_cost=("mask_cost", "mean"),
            past_gain=("past_gain", "mean"),
            guard=("guard", "mean"),
        )
        .reset_index()
    )
    out.to_csv(HERE / "holiday_dates.csv", index=False)
    print(out[out.supported < out.cases].round(3))
    rows = []
    for g in ["gain", "past_gain"]:
        z = c.dropna(subset=["contrast"]).copy()
        z["gain"] = z[g]
        for how in ["all_dates", "early_to_late", "expanding"]:
            rows.append(dict(scale=g, **transfer(z, how)))
    out = pd.DataFrame(rows)
    assert np.isclose(out.iloc[0].mse_week, 118.777356, atol=0.002)
    print(out.round(3).to_string(index=False))
    out.to_csv(HERE / "holiday_transfer.csv", index=False)


if __name__ == "__main__":
    main()
