# ruff: noqa: E402
"""Exploratory D1 transfer, restricted local inputs only. No raw predictions written.

Run from repository root with .venv/bin/python. For audit of this historical
roster, not real-time deployment. Each estimator sees donors only. Recipient
history is used for constructing local features and for scoring.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [
    str(ROOT / "code" / sub)
    for sub in ("src", "scripts/hospital_forecast", "scripts/research_scope")
]
from design import TZ, load
from horizon_baselines import TRAINED_LEVELS, features
from horizon_weather import temperature
from updated_mobility import source

from sense_energy.config import DATA_DIR
from sense_energy.data.mobility import ATTRIBUTION
from sense_energy.experiments.features import _holiday_set

ALPHAS = np.array(TRAINED_LEVELS)
ARMS = ("base", "visits")


def duplicate_index(roster):
    """Confirm duplicate pair from pre-test observations at the affected two-meter site."""
    p = DATA_DIR / "processed/elec/meter"
    ix = pd.read_parquet(p / "series_index.parquet")
    pairs = ix[ix.site_code.isin(roster.site)].groupby("site_code")
    meter = pd.read_parquet(p / "wide_raw.parquet").loc[:"2024-09-29"]
    ids = []
    for site, g in pairs:
        if len(g) == 2:
            left, right = meter[g.series_id].to_numpy().T
            if np.isfinite(left).sum() > 10000 and np.array_equal(left, right, equal_nan=True):
                ids.append(roster.index[roster.site == site].item())
    assert len(ids) == 1
    return ids[0]


def panel():
    out, issues, a = load("mobility")
    r = pd.read_csv(out / "roster.csv")
    assert (r.site.to_numpy()[issues.j] == issues.site).all()
    r["trust"] = pd.factorize(r.organisation_name.str.strip(), sort=True)[0]
    assert len(r) == 31 and r.trust.nunique() == 15 and min(r.trust) == 0
    jdup = duplicate_index(r)
    for field in ("y", "hist"):
        a[field][:, jdup] /= 2
    # Retain the extract's fixed 48-slot wall grid for lags. Omit the autumn
    # transition as a target. Supply physical UTC only to the weather lookup.
    clock = pd.to_datetime(a["utc"])
    assert clock.equals(pd.date_range(clock.min(), clock.max(), freq="30min"))
    a["utc"] = clock.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").asi8
    phase = np.arange(len(clock)) % 48 / 48 * 2 * np.pi
    dow = clock.dayofweek / 7 * 2 * np.pi
    holiday = clock.normalize().isin(pd.to_datetime(list(_holiday_set(range(2024, 2025)))))
    a["calendar"] = np.column_stack(
        (np.sin(phase), np.cos(phase), np.sin(dow), np.cos(dow), holiday)
    ).astype("float32")
    spans = {
        "train": ("2024-04-01", "2024-09-29"),
        "val": ("2024-10-01", "2024-10-30"),
        "test": ("2024-11-01", "2024-12-31"),
    }
    dates = pd.concat(
        [
            pd.DataFrame({"day": pd.date_range(*bounds), "part": part})
            for part, bounds in spans.items()
        ],
        ignore_index=True,
    )
    dates = dates.loc[dates.day.ne("2024-10-27")]
    f = dates.merge(r[["site", "trust"]].reset_index(names="j"), how="cross")
    f["first"] = clock.get_indexer(f.day)
    f["last"] = f["first"] - 16  # previous day 16:00 inclusive
    f["n"] = 48
    assert (clock[f["last"]] == f.day - pd.Timedelta(hours=8)).all()
    assert f["last"].min() > 4 * 336 and f["first"].max() + 47 < len(clock)
    ok = np.isfinite(
        a["y"][f["last"].to_numpy()[:, None] + np.arange(-335, 1), f.j.to_numpy()[:, None]]
    )
    f = f[(ok.mean(1) >= 0.8) & ok[:, -48:].any(1)].reset_index(drop=True)
    for lhs, rhs in (("train", "val"), ("val", "test")):
        assert f.loc[f.part.eq(lhs), "first"].max() + 47 < f.loc[f.part.eq(rhs), "last"].min()
    x, _, scale, y, valid = features(f, a)
    tmp = temperature(f, a, 1).ravel()
    x["temp"] = tmp
    x["heat"] = np.maximum(15.5 - tmp, 0)
    x["cool"] = np.maximum(tmp - 18, 0)
    v, _, _, crosswalk = source()
    v = v[crosswalk.loc[r.site].to_numpy()]

    def lag(days):
        ix = v.index.get_indexer(f.day - pd.Timedelta(days=days))
        assert days >= 2 and (ix >= 0).all()
        return np.log1p(v.to_numpy()[ix, f.j])

    extra = {}
    for name, shift in (("visits", 0), ("week_older", 7)):
        extra[name] = np.column_stack([lag(d + shift) for d in (2, 7)])
    extra["relative"] = np.column_stack(
        [
            lag(d) - np.nanmedian(np.column_stack([lag(d + 7 * i) for i in range(1, 5)]), axis=1)
            for d in (2, 7)
        ]
    )
    # Keep missing predictors, never select on future visit availability.
    meta = f[["day", "j", "trust", "part"]].iloc[np.arange(len(y)) // 50].reset_index(drop=True)
    use = valid & np.isfinite(y)
    meta = meta[use].reset_index(drop=True)
    meta["y"], meta["scale"] = y[use], scale[use]
    meta["norm"] = meta.j.map(meta[meta.part.eq("train")].groupby("j").y.mean())
    assert meta.norm.gt(0).all()
    print(
        meta.groupby("part").agg(
            rows=("j", "size"),
            days=("day", "nunique"),
            sites=("j", "nunique"),
            trusts=("trust", "nunique"),
        ),
        flush=True,
    )
    print("issued temperature %", 100 * np.isfinite(tmp[use]).mean(), flush=True)
    x = x.to_numpy(dtype=np.float32)[use]
    arms = {
        "base": x,
        **{
            name: np.column_stack((x, np.repeat(vals, 50, axis=0)[use])).astype("float32")
            for name, vals in extra.items()
        },
    }
    for name, z in arms.items():
        print(
            name,
            "test rows with missing values",
            np.isnan(z[meta.part.eq("test")]).any(1).sum(),
            flush=True,
        )
    return meta, arms


def fit(meta, xs, fold, arm):
    held = meta.trust.eq(fold).to_numpy()
    train = meta.part.eq("train").to_numpy() & ~held
    val = meta.part.eq("val").to_numpy() & ~held
    test = meta.part.eq("test").to_numpy() & held
    assert set(meta.trust[train | val]).isdisjoint(meta.trust[test]) and test.any()
    xt, xv, xf = (xs[arm][i] for i in (train, val, test))
    target = (meta.y / meta.scale).to_numpy()
    y, scale = meta.y.to_numpy()[test], meta.scale.to_numpy()[test]
    q = []
    for alpha in ALPHAS:
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=275,
            num_leaves=31,
            min_child_samples=60,
            max_bin=127,
            learning_rate=0.06,
            random_state=413,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        m.fit(
            xt,
            target[train],
            eval_set=[(xv, target[val])],
            eval_metric="quantile",
            callbacks=[lgb.early_stopping(22, verbose=False)],
        )
        q.append(m.booster_.predict(xf, num_threads=1) * scale)
    q = np.maximum(0, np.sort(np.column_stack(q), axis=1))
    assert np.isfinite(q).all()

    # Check that the thirteen-level interpolation has the same CRPS as the seven knots.
    qt = np.vstack([np.interp(LEVELS, ALPHAS, x) for x in q])
    v = crps13(y, qt, LEVELS)
    np.testing.assert_allclose(v, crps13(y, q, ALPHAS), atol=1e-8)
    pred = meta.loc[test, ["day", "trust", "j"]].copy()
    pred["crps"] = 100 * v / meta.norm.to_numpy()[test]
    pred["arm"] = arm
    return pred


def trust_mean(meta, xs, h, arm, cache):
    outfile = cache / f"{h:02d}_{arm}.csv" if cache else None
    if outfile and outfile.is_file():
        return pd.read_csv(outfile)
    part = fit(meta, xs, h, arm)
    u = part.groupby(["trust", "arm"]).agg(n=("crps", "size")).reset_index()
    u["crps"] = part.groupby("j").crps.mean().mean()
    if outfile:
        tmp = outfile.with_suffix(".tmp")
        u.to_csv(tmp, index=False)
        tmp.replace(outfile)
    print("fold complete", h, arm, flush=True)
    return u


if __name__ == "__main__":
    meta, xs = panel()
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "forecast_score", ROOT / "code/scripts/hospital_forecast_v2/score.py"
    )
    sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
    if "common" in sys.modules:
        del sys.modules["common"]
    scorer = module_from_spec(spec)
    spec.loader.exec_module(scorer)
    crps13, LEVELS = scorer.crps13, scorer.LEVELS
    # Optional job-specific cache contains one score and a count per omitted trust.
    cache = Path(os.environ["VISIT_CACHE"]) if "VISIT_CACHE" in os.environ else None
    if cache:
        cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get("VISIT_WORKERS", 4))) as pool:
        futures = [
            pool.submit(trust_mean, meta, xs, h, a, cache)
            for h in sorted(meta.trust.unique())
            for a in ARMS
        ]
        results = pd.concat([j.result() for j in futures])
    losses = results.pivot(index="trust", columns="arm", values="crps")
    assert len(losses) == 15 and results.n.sum() == 2 * 87204 and losses.notna().all().all()
    delta = (losses.visits - losses.base).to_numpy()
    lo, hi = np.quantile(
        np.random.default_rng(413).choice(delta, (3999, 15)).mean(1), [0.025, 0.975]
    )
    out = dict(
        half_hours=results.n.sum() // 2,
        baseline=losses.base.mean(),
        visits=losses.visits.mean(),
        change=delta.mean(),
        lo=lo,
        hi=hi,
        trusts_better=(delta < 0).sum(),
    )
    pd.DataFrame([out]).to_csv(HERE / "visits_crps.csv", index=False)
    print(out)
    print(ATTRIBUTION)
