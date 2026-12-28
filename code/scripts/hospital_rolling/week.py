"""Reduce the original forecast runs for local use, keeping the 51 members in RAM."""

import time

import numpy as np
from grid import END, PRIV, load, pd, save
from stream import DAYS, PREFIX, RAM, STEP, grid


def reduce_run(x):
    steps = np.arange(0, 229, 6)
    ix = np.searchsorted(STEP, steps)
    assert np.all(STEP[ix] == steps)
    t, td, u, v = x[:4, ix].astype("f")

    def e(temp):
        return np.exp(17.625 * temp / (243.04 + temp))

    values = {"temp": t, "humidity": np.clip(e(td) / e(t), 0, 1), "wind": np.hypot(u, v)}
    for f, k in [(4, "rain"), (5, "sun")]:
        z = x[f, ix].copy()
        z[0] = 0
        z[1:25] = (z[1:25] + x[f, ix[1:25] - 1]) * 0.5
        values[k] = np.maximum(0, z) * (21600 if k == "rain" else 1)
    out = {}
    for k, z in values.items():
        out[k] = z[:, 0, :].T
        n = np.isfinite(z).sum(1)
        if n.min() < 40:
            raise ValueError(f"{k} has fewer than 40 valid members")
        out[k + "_mean"] = np.nanmean(z, 1).T
        out[k + "_sd"] = np.nanstd(z, axis=1).T
    return out


def make(smoke):
    _, inv = grid()
    old = load("ifs")
    outputs = {}
    for i, day in enumerate(DAYS):
        if smoke and str(day.date()) not in [
            "2025-07-01",
            "2023-02-11",
            "2026-03-29",
            "2024-10-27",
        ]:
            continue
        path = PREFIX / f"{i:04d}.npz"
        original = RAM / "source" / path.name
        if original.exists():
            path = original
        while not path.exists():
            if time.time() > END - 120:
                raise TimeoutError(path)
            time.sleep(10)
        with np.load(path) as f:
            assert f["init"] == day.value
            values = reduce_run(f["values"])
        for k, z in values.items():
            if k not in outputs:
                outputs[k] = np.full((len(DAYS), 40, 39), np.nan, "f")
            outputs[k][i] = z
    losses = []
    for k, z in outputs.items():
        n = int(np.isnan(z).sum())
        if k not in old:
            print(k, "missing", n, flush=True)
            continue
        dif = z[:, inv[:77], 1:9] - old[k][:, :, 1:9]
        print(
            k,
            "missing",
            n,
            "overlap",
            np.isfinite(dif).sum(),
            "MAD",
            np.nanmean(np.abs(dif)),
            flush=True,
        )
        losses.append(
            [
                k,
                n,
                np.isfinite(dif).sum(),
                np.nanmean(np.abs(dif)),
                np.nanmedian(np.abs(dif)),
                np.nanquantile(np.abs(dif), 0.99),
            ]
        )
    if not smoke:
        pd.DataFrame(
            losses,
            columns=[
                "feature",
                "missing_grid_values",
                "matched",
                "mae",
                "median_absolute_difference",
                "p99_absolute_difference",
            ],
        ).to_csv(PRIV / "weather_check.csv", index=False)
        for k, z in outputs.items():
            if not np.isfinite(z).all():
                bad = np.where(~np.isfinite(z).all(axis=(1, 2)))[0]
                print(k, "incomplete dates", DAYS[bad[:12]], flush=True)
        for label, j in [("main", inv[:77]), ("visit", inv[77:])]:
            save(RAM / (label + "_weather.npz"), **{k: z[:, j] for k, z in outputs.items()})


def attach(a, visit=False):
    key = "visit" if visit else "main"
    with np.load(RAM / (key + "_weather.npz")) as f:
        wx = dict(f)
    a["ifs"] = wx
    a["w"].update(wx)
    a["long"] = True


if __name__ == "__main__":
    import sys

    make("--smoke" in sys.argv)
