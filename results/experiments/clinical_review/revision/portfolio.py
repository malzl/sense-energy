"""Price-free, conditional test of day-ahead pooled reserve sizing across monitored sites."""

import sys

import numpy as np
import pandas as pd
from decisions import paired
from peaks import clinical
from study import crps13, r, readmodel, scale, w, write


def run(full=True):
    _, test, sub = w.panel()
    models = {
        "archived Chronos": readmodel(w.MODELS[w.ISSUED]),
        "refitted tree": readmodel(w.MODELS["refitted tree"]),
    }
    if full:
        models["Chronos"] = clinical(test, sub)[0]
    rows = []
    stats = []
    for _, g in r.groupby("trust"):
        if len(g) < 2:
            continue
        js = np.sort(g.j.to_numpy())
        dates = test[test.j.isin(js) & ~test.clock_change & test.observed.eq(48)].reset_index(
            names="id"
        )
        table = dates.pivot(index="d", columns="j", values="id").reindex(columns=js).dropna()
        d = table.index.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        t = np.flatnonzero(end >= 28)
        donors = end[t, None] + np.arange(-28, 0)
        assert np.all(d[donors] <= d[t, None] - 2)
        ix = table.to_numpy(dtype=int)
        obs = w.y[d[:, None], js]
        hours = obs.sum(1)
        truth = hours.max(1)[t] * 2
        prior = w.valid[:, js].all(1) & (w.date < "2025-06-01")
        hist = w.y[prior][:, js].sum(1).max(1) * 2
        unit = 2 * scale[js].sum()
        assert len(hist) >= 250
        levels = np.array([0.8, 0.9, 0.95])
        forecasts = {
            "fixed": np.broadcast_to(np.quantile(hist, levels), (len(t), 3)),
            "last 28 joint days": np.quantile(2 * hours.max(1)[donors], levels, axis=1).T,
        }
        for name, m in models.items():
            q = np.maximum(m[ix].astype(float), 0)
            err = (obs - q[..., 6]) / np.maximum(
                0.01 * scale[js][None, :, None], q[..., 11] - q[..., 1]
            )
            rank = err[donors].transpose(0, 2, 3, 1).argsort(-1, kind="stable").argsort(-1)
            slots = w.interpolate(w.GRID, w.TAU, q[t])
            paths = np.take_along_axis(slots, rank, axis=-1)
            aggregate = np.sort(paths.sum(1).max(1), axis=1) * 2
            q13 = w.interpolate(w.TAU, w.GRID, aggregate)
            assert np.isfinite(q13).all()
            stats.append(
                dict(
                    rule=name,
                    n=len(t),
                    crps=100 * crps13(truth, q13).mean() / unit,
                    coverage=100 * ((truth >= q13[:, 1]) & (truth <= q13[:, -2])).mean(),
                )
            )
            forecasts[name] = w.interpolate(levels, w.GRID, aggregate)
            forecasts[name + " separate maxima"] = w.interpolate(
                levels, w.GRID, np.sort(2 * paths.max(2), axis=-1)
            ).sum(1)
            forecasts[name + " common rank"] = w.interpolate(levels, w.TAU, 2 * q[t].sum(1).max(1))
        for rank_cap in [0.50, 0.75, 0.90]:
            limit = np.quantile(hist, rank_cap)
            required = np.maximum(truth - limit, 0)
            for k, level in enumerate(levels):
                penalty = 1 / (1 - level)
                for name, pred in forecasts.items():
                    reserve = np.maximum(pred[:, k] - limit, 0)
                    shortfall = np.maximum(required - reserve, 0)
                    loss = reserve + penalty * shortfall
                    rows.append(
                        pd.DataFrame(
                            dict(
                                j=js[0],
                                slotday=test.slotday.to_numpy()[ix[t, 0]],
                                rule=name,
                                threshold=rank_cap,
                                quantile=level,
                                reserve_kw=reserve,
                                required_kw=required,
                                shortfall_kw=shortfall,
                                miss=100.0 * (shortfall > 1.0e-7),
                                loss=100 * loss / unit,
                                perfect=100 * required / unit,
                            )
                        )
                    )
    stat = (
        pd.DataFrame(stats)
        .groupby("rule")
        .agg(
            n=("n", "sum"),
            trusts=("n", "size"),
            crps=("crps", "mean"),
            coverage=("coverage", "mean"),
        )
    )
    assert (stat.n == 1924).all() and (stat.trusts == 12).all()
    np.testing.assert_allclose(stat.loc["archived Chronos", "crps"], 11.570, atol=0.001)
    data = pd.concat(rows, ignore_index=True)
    records = []
    for (cap, q), z in data.groupby(["threshold", "quantile"]):
        ref = z[z.rule == "last 28 joint days"].reset_index(drop=True)
        for k, g in z.groupby("rule"):
            g = g.reset_index(drop=True)
            np.testing.assert_array_equal(g[["j", "slotday"]], ref[["j", "slotday"]])
            metrics = (
                g[["j", "reserve_kw", "required_kw", "shortfall_kw", "miss", "loss", "perfect"]]
                .groupby("j")
                .mean()
                .mean()
            )
            delta = paired(g, np.ones(len(g), bool), (ref.loss - g.loss).to_numpy()[:, None])
            records.append(
                dict(
                    threshold=cap,
                    quantile=q,
                    rule=k,
                    n=len(g),
                    trusts=g.j.nunique(),
                    **metrics.to_dict(),
                    **delta.iloc[0].to_dict(),
                )
            )
    prefix = "" if full else "private/"
    write(prefix + "portfolio", records)
    write(prefix + "trust_scores", stat.reset_index())


if __name__ == "__main__":
    run("--check" not in sys.argv)
