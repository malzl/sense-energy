"""Distributions of day-ahead errors, with site-normalised and physical scores."""

import time

import numpy as np
import pandas as pd

# isort: split
from grid import DEST, END, PANEL, PRIV, load

# isort: split
from common import load_panel
from features import prepare_inputs
from score import Panel, native_forecast, test_cases
from summarise import publish


def run(tag):
    a, r = load_panel()
    c = test_cases(1)
    p = Panel(c, a, r)
    q, levels = native_forecast(1, "large_c32768_" + tag, c)
    err = p.losses(q, levels)
    del q
    g = prepare_inputs(load("main"))
    s = p.site
    t = c["first"].to_numpy()[p.case] + p.slotpos
    assert (p.y == g["y"][t, s]).all()
    bias = 100 * err["bias"] / p.scale
    score = 100 * err["crps"] / p.scale
    day = t // 48
    widths = 100 * err["width80"] / p.scale
    rows = []
    rng = np.random.default_rng(20261222)
    wt = rng.exponential(size=(3999, 1 + p.block.max()))
    groups = {
        "cohort": np.zeros(len(s), int),
        "service": g["service"][s],
        "chp": g["chp"][s],
        "area": pd.qcut(g["area"], 3, labels=False)[s],
        "cluster": g["cluster"][s],
        "weekday": np.where(g["holiday"][t], 7, g["weekday"][t]),
        "month": g["month"][t],
        "holiday_distance": g["proximity"][t].clip(max=4),
        "clock_hour": g["slot"][t] // 2,
        "issued_temperature": g["regime"][day, s],
    }

    def bootstrap(idx):
        cat = p.block[idx] * 77 + s[idx]
        count = np.bincount(cat, minlength=77 * wt.shape[1]).reshape(-1, 77)
        loss = np.bincount(cat, weights=score[idx], minlength=count.size).reshape(-1, 77)
        active = count.sum(0) > 0
        count, loss = count[:, active], loss[:, active]
        if np.count_nonzero(count.sum(1)) < 8:
            return [np.nan, np.nan]
        return np.quantile(((wt @ loss) / (wt @ count)).mean(1), [0.025, 0.975])

    def add(key, value, idx):
        j = s[idx]
        n = np.bincount(j, minlength=77)

        def mean(v):
            sums = np.bincount(j, weights=v[idx], minlength=77)
            return (sums[n > 0] / n[n > 0]).mean()

        residual = bias[idx]
        qu = np.quantile(residual, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        ae = np.abs(residual)
        top = np.quantile(ae, 0.95)
        low, high = bootstrap(idx)
        return dict(
            model=tag,
            group=key,
            band=value,
            sites=(n > 0).sum(),
            n=len(j),
            crps_pct=mean(score),
            lo95=low,
            hi95=high,
            crps_kw=2 * mean(err["crps"]),
            bias_pct=mean(bias),
            mae_pct=mean(np.abs(bias)),
            mae_kw=2 * mean(err["ae"]),
            coverage80=100 * mean(err["cover80"]),
            width_pct=mean(widths),
            under_pct=100 * mean(bias < 0),
            p95_abs=top,
            p99_abs=np.quantile(ae, 0.99),
            share_abs_above_p95=ae[ae >= top].sum() / max(ae.sum(), 1.0e-12),
            **dict(zip(["q01", "q05", "q25", "q50", "q75", "q95", "q99"], qu, strict=True)),
        )

    for k, values in groups.items():
        for v in np.unique(values[np.isfinite(values)]):
            rows.append(add(k, v, np.flatnonzero(values == v)))
    public = pd.DataFrame(rows)
    publish(public, DEST / f"residuals_{tag}.csv")
    points = []
    for i in range(77):
        points.append(add("site", i, np.flatnonzero(s == i)))
    publish(pd.DataFrame(points), PRIV / f"points_{tag}.csv")
    events = []
    for d in np.unique(day[g["holiday"][t] > 0]):
        events.append(
            add(
                "bank_holiday",
                str(pd.Timestamp(g["wall"][48 * d]).date()),
                np.flatnonzero(day == d),
            )
        )
    publish(pd.DataFrame(events), DEST / f"events_{tag}.csv")
    print(tag, public.crps_pct.iloc[0], flush=True)


if __name__ == "__main__":
    for key in ["none", "temp", "flag", "tempclim"]:
        p = PANEL / "forecasts_native/d01" / ("large_c32768_" + key + ".npz")
        while key != "temp" and not p.exists() and time.time() < END:
            time.sleep(60)
        if key == "temp" or p.exists():
            run(key)
