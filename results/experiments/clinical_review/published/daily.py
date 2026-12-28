"""Published peak intensity models adapted to the local 16:30 forecast origin."""

import io
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
DIRECT = HERE.parent / "direct"
sys.path.insert(0, str(DIRECT))
import evaluate  # noqa: E402
from common_direct import LEVELS, V2, panel  # noqa: E402


def inputs(c, sub):
    with np.load(V2 / "panel.npz") as z:
        y = z["y"].reshape(-1, 48, 77).astype(float)
        past = z["hist"].reshape(y.shape).astype(float)
    with np.load(V2 / "inputs/temperature_cases_d01.npz") as z:
        for k in ("j", "first", "last", "day"):
            assert np.array_equal(c[k], z[k])
        temp = z["future"].astype(float)
        p = z["past"].astype(float)
    levels = lfilter([0.05], [1, -0.95], p, axis=0, zi=0.95 * p[:1, :])[0]
    take = c.eligible & ~c.clock_change & c.observed.eq(48) & c.usable
    u = c[take]
    d = u.d.to_numpy()
    j = u.j.to_numpy()
    assert (u["last"] == (d - 1) * 48 + 32).all()
    assert d.min() >= 7
    partial = past[d - 1, :33, j]
    full = past[d - 2, :, j]
    target = y[d, :, j].max(axis=1)
    assert np.isfinite(target).all()
    # The entire preceding date was forecast at the previous issue. The chained
    # series includes the final 15 slots on that date and then the forecast
    # available now for the next 48 slots. It contains no realised temperature.
    forecast = temp[u.index]
    assert np.array_equal(forecast, p.reshape(y.shape)[d, :, j])
    smooth = levels.reshape(y.shape)[d, :, j]
    day = (u.day.dt.dayofyear.to_numpy() - 1) / (365 + u.day.dt.is_leap_year.to_numpy().astype(int))
    offset = (u.day - pd.Timestamp("2025-06-01")).dt.days.to_numpy()
    block = offset // 28
    pick = pd.Index(sub.source).get_indexer(u.index)
    assert np.array_equal(np.sort(pick[pick >= 0]), np.arange(len(sub)))
    df = pd.DataFrame(
        dict(
            id=j,
            take=pick,
            day=offset,
            block=block,
            cut=28 * block - 2,
            past=(offset <= -2).astype(int),
            annual=day,
            dow=u.weekday.to_numpy(),
            weekend=(u.weekday >= 5).astype(int).to_numpy(),
            y=target,
            lag=partial.max(1),
            instant=partial.argmax(1),
            variability=partial.std(1, ddof=1),
            full=full.max(1),
            sd_full=full.std(1, ddof=1),
            week=past[d - 7, :, j].max(1),
            tmax=forecast.max(1),
            tmin=forecast.min(1),
            t95max=smooth.max(1),
            t95min=smooth.min(1),
        )
    )
    assert np.isfinite(df.to_numpy()).all()
    assert np.array_equal(df[df["take"] >= 0].sort_values("take").id, sub.j)
    return df.to_csv(index=False, float_format="%.11g"), y[
        sub.d.to_numpy(), :, sub.j.to_numpy()
    ].max(1)


def run(names):
    c, _, sub = panel()
    matrix, target = inputs(c, sub)
    scales = pd.read_csv(V2 / "roster.csv").sort_values("j").scale_kwh.to_numpy()[sub.j]
    own = {}
    for name in names:
        cache = HERE / (name + ".npz")
        if not cache.exists() or os.environ.get("REBUILD_MODEL") == name:
            print("Fitting", name, flush=True)
            out = subprocess.run(
                ["Rscript", "--vanilla", str(HERE / "fit.R"), name],
                input=matrix,
                text=True,
                stdout=subprocess.PIPE,
                check=True,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            tab = pd.read_csv(io.StringIO(out.stdout)).sort_values("take")
            assert np.array_equal(tab["take"], np.arange(len(sub)))
            q = tab.mu.to_numpy()[:, None] + tab.sigma.to_numpy()[:, None] * ndtri(LEVELS)[None, :]
            print(
                name,
                tab[["fit_n", "edf", "converged", "outer"]].agg(["min", "median", "max", "mean"]),
                flush=True,
            )
            print("nonpositive rows", int((q[:, 0] <= 0).sum()), flush=True)
            q = np.maximum(q, 0)
            np.savez(
                cache,
                case_index=sub.index,
                levels=LEVELS,
                quantiles=q,
                **{k: tab[k].to_numpy() for k in ["fit_n", "edf", "converged", "outer"]},
            )
        with np.load(cache) as z:
            assert np.array_equal(z["case_index"], sub.index) and np.array_equal(
                z["levels"], LEVELS
            )
            assert np.all(z["outer"] == 1)
            assert np.all(np.diff(z["quantiles"], axis=1) >= 0)
            own[name] = z["quantiles"]
    np.savez(HERE / "forecasts.npz", case_index=sub.index, levels=LEVELS, **own)
    with np.load(DIRECT / "forecasts.npz") as z:
        assert np.array_equal(z["case_index"], sub.index) and np.array_equal(z["levels"], LEVELS)
        qs = {k: z[k] for k in z.files if k not in ("case_index", "levels")}
    # Retain only aggregate tables from the common scorer.
    with TemporaryDirectory(dir=HERE) as dest:
        evaluate.HERE = Path(dest)
        evaluate.report(sub, target, scales, {**qs, **own})
        for name in ("scores.csv", "pairs.csv", "services.csv"):
            (Path(dest) / name).replace(HERE / name)


if __name__ == "__main__":
    run(sys.argv[1:] or ["gilbert", "gilbert_full_day", "amara_ouali", "gilbert_refit"])
