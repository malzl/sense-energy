"""Development test with an issued temperature forecast and frozen Chronos-3 Large."""

import numpy as np
import pandas as pd
import torch
import transport as tr
from experiments import OUT, boot
from headroom import targets
from weather_pilot import cases, donors, paths

tr.torch = torch


def pack(group, y, q, hist):
    ts = group.day.dt.dayofweek.to_numpy()
    a = donors(group)
    ii = a.clip(min=0)
    d = group.date.to_numpy()
    fc = q["temp"][:, :, 6]
    c = targets(fc)
    data = dict(
        hist=y[ii],
        fc=fc[ii],
        direct=c[ii],
        current=fc,
        next=c,
        actual=y,
        same=(ts[:, None] == ts[ii]),
        work=(ts[:, None] < 5) == (ts[ii] < 5),
        age=d[:, None] - d[ii],
    )
    # At the start of the archive the historical donor forecasts are weekly persistence.
    rows = np.flatnonzero(np.isfinite(hist[7:] - hist[:-7]).all(1))[-28:]
    mask = a < 0
    ia = rows[(a[mask] + 28)]
    data["hist"][mask] = hist[ia + 7]
    data["fc"][mask] = hist[ia]
    data["direct"][mask] = targets(hist[ia])
    data["same"][mask] = False
    data["work"][mask] = False
    data["age"][mask] = 56
    z = tr.features(data)
    for k, v in paths(group, y, q, hist):
        if k in [
            "temp_pit",
            "temp_scaled_rank",
            "temp_error_rank",
            "temp_half",
            "temp_residual",
            "temp_scaled_residual",
        ]:
            z[k] = v
    return {k: v.astype("float32") for k, v in z.items()}


def load():
    dates, series, groups, arrays = [], [], [], []
    for i, (group, y, q, hist) in enumerate(cases()):
        dates.extend(group.date)
        series.extend(np.repeat(i, len(y)))
        groups.extend(group.trust)
        arrays.append(pack(group, y, q, hist))
    return (
        np.array(dates),
        np.array(series),
        np.array(groups),
        {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]},
    )


def convert(x, mask):
    return {k: torch.from_numpy(v[mask]) for k, v in x.items() if not k.startswith("temp_")}


def pilot():
    day, j, g, x = load()
    fit = day < 219
    test = day >= 220
    v = {k: a[test] for k, a in x.items()}
    sc = {name: tr.scores(a.clip(min=0), v) for name, a in v.items() if name.startswith("temp_")}
    sc["direct"] = tr.scores(v["direct"].clip(min=0), v, True)
    train = convert(x, fit)
    evaldata = convert(x, test)
    for name in ["joint", "scalar", "slot"]:
        z = tr.train(train, evaldata, name)
        sc[name] = tr.scores(z, v, name == "scalar")
        print(name, len(z), flush=True)
    names = list(sc)
    metrics = ["mean", "peak", "ramp", "two_step", "range", "excess", "slot"]
    val = np.stack(list(sc.values()), axis=1)
    sites, b = boot(val.reshape(len(val), -1), day[test], j[test], g[test], draws=1500)
    sites = sites.reshape(-1, len(names), 7)
    b = b.reshape(-1, len(names), 7)
    print(
        pd.DataFrame(100 * sites.mean(0), index=names, columns=metrics).round(3).to_string(),
        flush=True,
    )
    rows = []
    for ref in names:
        r = names.index(ref)
        for k, model in enumerate(names):
            for i, metric in enumerate(metrics):
                if not np.isfinite(sites[:, [r, k], i]).all():
                    continue
                gain = 100 * (1 - sites[:, k, i].mean() / sites[:, r, i].mean())
                ll, hi = np.percentile(100 * (1 - b[:, k, i] / b[:, r, i]), [2.5, 97.5])
                rows.append(
                    dict(
                        metric=metric,
                        model=model,
                        reference=ref,
                        cases=len(val),
                        sites=len(sites),
                        crps=100 * sites[:, k, i].mean(),
                        gain=gain,
                        low=ll,
                        high=hi,
                        wins=(sites[:, k, i] < sites[:, r, i]).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "strong.csv", index=False)


if __name__ == "__main__":
    pilot()
