"""Chronological weekly load forecasts of SENSE clinical sites and trust aggregates."""

from pathlib import Path
import os, sys

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT.parent / "preserved"))
from repair import configure, torch, fit, CAPS, pd, np, CACHE, BASE, gather, ranks, GRID
from chronos_control import pipeline, predict
from budgeted import fit_budget

HERE = BASE.parent / "hospital_forecast_v2"


def build(kind):
    with np.load(HERE / "panel.npz") as a:
        y = a["y"].astype(float).reshape(-1, 48, 77)
        x = a["hist"].astype(float).reshape(-1, 48, 77)
        clock = a["clock_change"][::48].astype(bool)
        dates = pd.DatetimeIndex(a["day"][::48])
    assert np.isfinite(x).all()
    roster = pd.read_csv(HERE / "roster.csv").sort_values("j")
    groups = pd.factorize(roster.trust)[0]
    if kind == "trusts":
        y = np.stack([y[:, :, groups == k].sum(2) for k in np.unique(groups)], axis=-1)
        x = np.stack([x[:, :, groups == k].sum(2) for k in np.unique(groups)], axis=-1)
        groups = np.unique(groups)
    n = y.shape[2]
    y = y.reshape(len(y), 24, 2, n).sum(2).transpose(0, 2, 1)
    x = x.reshape(len(x), 24, 2, n).sum(2).transpose(0, 2, 1)
    dates_ix = np.arange(len(dates))
    assert np.isfinite(x).all() and (x >= 0).all()
    mondays = np.flatnonzero((dates.dayofweek == 0) & (dates_ix >= 28) & (dates_ix + 7 <= len(y)))
    j, q = np.meshgrid(np.arange(n), mondays, indexing="ij")
    q, j = q.ravel(), j.ravel()
    context = q[:, None] + np.arange(-28, 0)
    target = q[:, None] + np.arange(7)
    assert np.all(context.max(1) == q - 1) and np.all(target.min(1) == q)
    h = x[context, j[:, None]].reshape(len(q), -1)
    truth = y[target, j[:, None]].reshape(len(q), -1)
    ok = np.isfinite(truth).all(1) & (~clock[target].any(1))
    ok &= np.isfinite(y[context, j[:, None]]).mean((1, 2)) >= 0.8
    ok &= np.isfinite(y[q - 1, j]).any(1)
    ok &= h.mean(1) > 0
    h, truth, q, j = h[ok], truth[ok], q[ok], j[ok]
    norm = h.mean(1)
    print(kind, "complete weekly forecasts", len(q), flush=True)
    file = CACHE / (kind + "_weekly_forecast.npy")
    if not file.exists():
        p = pipeline()
        torch.set_num_threads(4)
        forecasts = []
        for i in range(0, len(q), 64):
            v = predict(p, h[i : i + 64])
            if i == 0:
                standalone = predict(p, h[:1])
                assert np.max(np.abs(v[:1] - standalone)) / norm[0] < 1.0e-4
            forecasts.append(v)
            if i % 1024 == 0:
                print(kind, i, flush=True)
        forecast = np.concatenate(forecasts)
        assert np.isfinite(forecast).all()
        np.save(file, forecast)
    else:
        forecast = np.load(file)
    torch.set_num_threads(1)
    assert forecast.shape == (len(q), 168, 28)
    error = (truth - np.median(forecast, axis=-1)) / np.maximum(
        forecast[:, :, 24] - forecast[:, :, 3], 0.01 * norm[:, None]
    )
    result = []
    audits = []
    for train in (True, False):
        start = pd.Timestamp("2024-06-01" if train else "2025-06-01")
        stop = pd.Timestamp("2025-06-01" if train else "2026-05-09")
        ix = np.flatnonzero((dates[q] >= start) & (dates[q + 6] < stop))
        picked = []
        donors = []
        for i in ix:
            prev = np.flatnonzero((j == j[i]) & (q + 7 <= q[i]))[-28:]
            if len(prev) < 20:
                continue
            picked.append(i)
            donors.append(prev[np.floor(GRID * len(prev)).astype(int)])
        picked = np.asarray(picked)
        donors = np.asarray(donors)
        assert np.all(j[donors] == j[picked, None]) and np.all(q[donors] + 7 <= q[picked, None])
        hq = forecast[picked].transpose(0, 2, 1) / norm[picked, None, None]
        historical = gather(hq, ranks(error[donors]))
        np.testing.assert_array_equal(np.sort(historical, axis=1), hq)
        obs = truth[picked] / norm[picked, None]
        meta = pd.DataFrame(
            dict(
                j=j[picked],
                cluster=groups[j[picked]],
                day=q[picked],
                b=(q[picked] - dates.searchsorted(start)) // 14,
                week=dates[q[picked]].dayofweek,
            )
        )
        result.append((meta, historical, obs))
        label = "train" if train else "test"
        np.savez(CACHE / f"chronos_{kind}_{label}_x.npz", h=historical, y=obs)
        np.save(
            CACHE / f"chronos_{kind}_{label}_other.npy", truth[donors] / norm[picked, None, None]
        )
        meta.to_csv(CACHE / f"chronos_{kind}_{label}_meta.csv", index=False)
        audits.append(
            dict(
                sample=kind,
                period=label,
                sites=meta.j.nunique(),
                clusters=meta.cluster.nunique(),
                origin_weeks=meta.day.nunique(),
                weeks=len(picked),
                fully_observed=len(ix),
                start=dates[q[picked].min()],
                end=dates[q[picked].max() + 6],
                latest_observed=int(np.min(q[picked, None] - q[donors] - 6)),
            )
        )
        print(audits[-1], flush=True)
    assert result[0][0].day.max() + 7 <= result[1][0].day.min()
    pd.DataFrame(audits).to_csv(ROOT / f"{kind}_chronology.csv", index=False)
    return result


def study(kind):
    tr, te = build(kind)
    parts = []
    for c in CAPS:
        parts.append(fit(kind, "chronos", c, tr, te))
        for ix, key in enumerate(("scores", "weights")):
            pd.concat([r[ix] for r in parts], ignore_index=True).to_csv(
                ROOT / f"{kind}_{key}.csv", index=False
            )
    import budgeted

    budgeted.ROOT = ROOT
    fit_budget(kind, "chronos")


if __name__ == "__main__":
    configure()
    study(sys.argv[1])
