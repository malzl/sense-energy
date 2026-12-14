"""Geographical proximity and one-day electricity forecasts at the 77 clinical sites.

Run this script from the repository root with the project Python environment.
Input files are read only. The output contains aggregate estimates only.
"""

# ruff: noqa: E402 -- limit numerical threads before the scientific imports.
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path("code/scripts/hospital_forecast_v2").resolve()))
from common import DATA, OUT, load_panel, target_index
from common import LEVELS as LEVELS
from score import Panel, crps13, test_cases

HERE = Path(__file__).resolve().parent
START = pd.Timestamp("2025-07-01")
FREQ = 28
SEED = 413
DRAWS = 3999


def geography(roster):
    """Distances between unrounded postcode centroids in the British National Grid."""
    assert roster.site.is_unique and np.array_equal(roster.j, np.arange(len(roster)))
    g = pd.read_parquet(
        DATA / "geo/sites_geo.parquet", columns=["site_code", "eastings", "northings"]
    )
    xy = g.set_index("site_code", verify_integrity=True).loc[roster.site].to_numpy(float)
    assert np.isfinite(xy).all() and roster.trust.notna().all()
    trust = roster.trust.to_numpy()
    return cdist(xy, xy) / 1000, trust[:, None] == trust[None, :]


def kriging(values, distance, allow, k=8, length=60.0):
    """Simple kriging of the error available on the issue date, excluding the target site.

    Fixed Matérn 3/2 specification from the earlier hospital forecasting experiment.
    The spatial variance is one, with a further 0.35 on the diagonal. The length
    parameter is in km, not a cut-off. Missing donors are skipped at each issue.
    """
    u = np.sqrt(3) * distance / length
    cov = (1 + u) * np.exp(-u)
    matrix = cov + 0.35 * np.eye(len(distance))
    eligible = allow & ~np.eye(len(distance), dtype=bool)
    masks, ids = np.unique(np.isfinite(values), axis=0, return_inverse=True)
    output = np.full_like(values, np.nan)
    for i, mask in enumerate(masks):
        if not mask.any():
            continue
        valid = mask[None, :] & eligible
        assert np.min(valid.sum(1)) >= k
        near = np.argsort(np.where(valid, distance, np.inf), axis=1, kind="stable")[:, :k]
        sites = np.arange(len(distance))[:, None]
        assert valid[sites, near].all() and not (near == sites).any()
        gram = matrix[near[:, :, None], near[:, None, :]]
        weights = np.linalg.solve(gram, cov[sites, near, None])[..., 0]
        output[ids == i] = np.einsum("sj,dsj->ds", weights, values[ids == i][:, near])
    return output


def averages(values, allow):
    """Average of contemporaneous errors at eligible sites, excluding the target."""
    ok = np.isfinite(values)
    w = (allow & ~np.eye(allow.shape[0], dtype=bool)).astype(float)
    count = ok.astype(float) @ w.T
    total = np.where(ok, values, 0) @ w.T
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def fit(x, y, dates, score):
    """Pooled OLS on daily scaled errors. Refit every four weeks using completed dates."""
    pred = np.full(len(y), np.nan)
    for day in pd.date_range(START, dates.max(), freq=f"{FREQ}D"):
        # At 16:30 the last complete local day is two dates before the target.
        train = (dates <= day - pd.Timedelta(days=2)) & np.isfinite(y) & np.isfinite(x).all(1)
        test = (dates >= day) & (dates < day + pd.Timedelta(days=FREQ)) & score
        assert train.any() and dates[train].max() < dates[test].min() - pd.Timedelta(days=1)
        beta = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
        pred[test] = x[test] @ beta
    assert np.isfinite(pred[score]).all()
    return pred[score]


def compare(which, a, r, cases, distance, same):
    """The input is a forecast issued the previous day, without future outcomes."""
    dates = pd.DatetimeIndex(cases.day)
    d = (dates - dates.min()).days.to_numpy()
    j = cases.j.to_numpy()
    scale = r.scale_kwh.to_numpy()[j]
    idx = target_index(cases)
    assert np.array_equal(idx[:, 0] - 16, cases["last"].to_numpy())
    assert np.all(pd.to_datetime(a["day"][idx[:, 0]]) == dates)
    q = np.load(OUT / "forecasts/d01" / f"large_c32768_{which}.npy", mmap_mode="r")
    assert q.shape == (len(cases), 48, 13)
    # First 33 readings on issue day end at 16:30. Keep complete intervals only.
    error = (a["y"][idx, j[:, None]].astype(float) - q[:, :, 6]) / scale[:, None]
    error[cases.clock_change.to_numpy()] = np.nan
    now = np.full((d.max() + 1, len(r)), np.nan)
    now[d, j] = error[:, :33].mean(1)
    target = error.mean(1)
    # Align issue-day signals with the following date's forecast. On the first date
    # there is no previous forecast, so all of its predictors are missing.
    prior = np.full_like(now, np.nan)
    prior[1:] = now[:-1]
    valid = np.isfinite(prior[d, j])
    assert np.all(idx[valid, 0] - 48 + 32 == cases["last"].to_numpy()[valid])
    score = valid & (dates >= START) & np.isfinite(target)
    loc = np.where(score)[0]
    panel = Panel(cases.iloc[loc].reset_index(drop=True), a, r)
    assert panel.mask.all() and len(panel.sites) == 77
    # Preserve the calendar origin for 14-day resampling blocks.
    qtest = q[loc].astype(float)
    assert np.all(np.diff(qtest, axis=-1) >= 0)
    others = np.ones_like(same)
    peer = averages(prior, others)
    trust = averages(prior, same)
    # The all-site mean is the fallback where no other trust site is available.
    columns = dict(
        constant=np.ones(len(d)),
        own=prior[d, j],
        others=peer[d, j],
        trust=np.where(np.isfinite(trust), trust, peer)[d, j],
    )
    for name, allowed, k, length in [
        ("nearby", others, 8, 60.0),
        ("distinct", distance > 0, 8, 60.0),
        ("external", (~same) & (distance > 0), 8, 60.0),
        ("short", others, 4, 15.0),
        ("long", others, 12, 180.0),
    ]:
        columns[name] = kriging(prior, distance, allowed, k, length)[d, j]
    common = ("constant", "own", "others")
    specs = {
        "original": (),
        "own": common[:2],
        "all": common,
        "trust": common + ("trust",),
        "nearby": common + ("nearby",),
        "joint": common + ("trust", "nearby"),
        "distinct": common + ("distinct",),
        "external": common + ("external",),
        "short": common + ("short",),
        "long": common + ("long",),
    }
    if which == "flag":
        specs = {k: v for k, v in specs.items() if k in ("original", "own", "all", "nearby")}
    losses = {}
    for key, fields in specs.items():
        z = qtest
        if fields:
            x = np.column_stack([columns[field] for field in fields])
            assert np.array_equal(np.isfinite(x).all(1), valid)
            shift = fit(x, target, dates, score) * scale[score]
            z = np.maximum(0, qtest + shift[:, None, None])
        losses[key] = crps13(panel.y, z.reshape(-1, 13))
    pairs = [
        ("own", "original"),
        ("all", "own"),
        ("nearby", "all"),
        ("nearby", "original"),
        ("nearby", "own"),
        ("trust", "all"),
        ("joint", "trust"),
        ("distinct", "all"),
        ("external", "all"),
        ("short", "all"),
        ("long", "all"),
    ]
    output = []
    for model, ref in pairs:
        if model not in losses:
            continue
        l1, l0 = losses[model], losses[ref]
        result = panel.paired(l1, l0, draws=DRAWS, seed=SEED)
        value, base = panel.scaled(l1), panel.scaled(l0)
        np.testing.assert_allclose(value - base, result["change"], atol=1e-10)
        output.append(
            dict(
                inputs=which,
                model=model,
                reference=ref,
                crps=value,
                reference_crps=base,
                **result,
                dates=dates[score].nunique(),
                site_days=int(score.sum()),
                observations=len(panel.y),
            )
        )
    daily = np.full_like(now, np.nan)
    daily[d, j] = target
    return pd.DataFrame(output), daily


def main():
    a, roster = load_panel()
    roster = roster.sort_values("j")
    cases = test_cases(1)
    dist, same = geography(roster)
    estimates, daily = [], {}
    for which in ("temp", "flag"):
        row, daily[which] = compare(which, a, roster, cases, dist, same)
        print(row.round(6).to_string(index=False), flush=True)
        estimates.append(row)
    pd.concat(estimates, ignore_index=True).to_csv(HERE / "forecasts.csv", index=False)


if __name__ == "__main__":
    main()
