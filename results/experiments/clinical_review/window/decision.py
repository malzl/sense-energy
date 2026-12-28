"""One continuous time window in the following local day. Save aggregate tables only."""

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "checks"))
from forecast_timing import GRID, MODELS, TAU, V2, interpolate, panel, score, timing  # noqa: E402

N = 3999
ISSUED = "issued temperature"
START = "08:00 to noon"
HOSPITAL = "fixed hospital"
SCHEDULE = "fixed hospital by weekday"
UPPER = "fixed hospital on high days"
BYSEASON = "fixed hospital by month"
RECENT = "recent days"
FOUR = "same weekday"
with np.load(V2 / "panel.npz") as a:
    y = a["y"].reshape(-1, 48, 77).transpose(0, 2, 1).astype(float)
    clock = a["clock_change"][::48].astype(bool)
    date = pd.DatetimeIndex(a["day"][::48])
r = pd.read_csv(V2 / "roster.csv").sort_values("j")
valid = np.isfinite(y).all(2) & ~clock[:, None]
acute = np.flatnonzero(r.acute)
assert len(acute) == 11
flat = []
pairs = []
validation = []
choices = []


def assemble(earlier, extra=None):
    yr = 2024 if earlier else 2025
    start = pd.Timestamp(yr, 6, 1)
    if earlier:
        test = pd.read_parquet(V2 / "inputs/confirm.parquet")
        test["d"] = test["first"] // 48
        test["slotday"] = (test.day - start).dt.days
        test = test[test.slotday < 364]
        with np.load(BASE / "dependence/earlier_peak_forecasts.npz") as z:
            sub = test.loc[z["case"]]
        scale = np.nanmean(y[date < "2024-05-31"], axis=(0, 2))
    else:
        _, test, sub = panel()
        scale = r.scale_kwh.to_numpy()
    period = "Earlier" if earlier else "Test"
    sub = sub[sub.j.isin(acute)]
    assert len(sub) == (3288 if earlier else 3043)
    assert (sub.issue == sub.day - timedelta(hours=7, minutes=30)).all()
    assert sub.issue.min() > start
    site = sub.j.to_numpy()
    day = sub.d.to_numpy()
    assert valid[day, site].all() and sub.j.nunique() == 11
    truth = timing(y[day, site])
    path = "confirm_d01" if earlier else "d01"
    models = {
        k: np.load(V2 / "forecasts" / path / (MODELS[k] + ".npy"), mmap_mode="r")
        for k in ("calendar", "seasonal temperature", ISSUED)
    }
    models.update(extra or {})
    predicted = {
        name: np.zeros_like(truth)
        for name in [HOSPITAL, SCHEDULE, BYSEASON, UPPER, RECENT, FOUR, *models]
    }
    high = np.zeros(len(sub), bool)
    nhistory = []
    for j in acute:
        g = test[(test.j == j) & ~test.clock_change & test.observed.eq(48)].sort_values("d")
        d = g.d.to_numpy()
        end = np.searchsorted(d, d - 2, side="right")
        t = np.flatnonzero(end >= 28)
        donors = end[t, None] + np.arange(-28, 0)
        ix = sub.index.get_indexer(g.index[t])
        assert (ix >= 0).all() and (day[ix] == d[t]).all()
        assert (d[donors] <= d[t, None] - 2).all() and valid[d[donors], j].all()
        history = np.flatnonzero(valid[:, j] & (date < start))
        assert date[history].max() + timedelta(days=1) <= sub.issue.min()
        prev = timing(y[history, j])
        maxima = y[history, j].max(1)
        threshold = np.quantile(maxima, 0.9)
        high[ix] = y[d[t], j].max(1) > threshold
        nhistory.append(len(history))
        predicted[HOSPITAL][ix] = prev.mean(0)
        predicted[UPPER][ix] = prev[maxima > threshold].mean(0)
        predicted[RECENT][ix] = timing(y[d[donors], j].transpose(0, 2, 1)).mean(2)
        for dow in range(7):
            k = ix[date.dayofweek[day[ix]] == dow]
            predicted[SCHEDULE][k] = prev[date.dayofweek[history] == dow].mean(0)
            pool = np.flatnonzero(valid[:, j] & (date.dayofweek == dow))
            cut = np.searchsorted(pool, day[k] - 2, side="right")
            assert (cut >= 4).all()
            last = pool[cut[:, None] + np.arange(-4, 0)]
            assert (last <= day[k, None] - 2).all()
            predicted[FOUR][k] = timing(y[last, j].transpose(0, 2, 1)).mean(2)
        for mo in range(1, 13):
            k = ix[date.month[day[ix]] == mo]
            if len(k):
                take = date.month[history] == mo
                predicted[BYSEASON][k] = prev[take].mean(0) if take.any() else prev.mean(0)
        for key, m in models.items():
            q = np.maximum(m[g.index].astype(float), 0)
            residual = (y[d, j] - q[..., 6]) / np.maximum(0.01 * scale[j], q[..., 11] - q[..., 1])
            rank = residual[donors].transpose(0, 2, 1).argsort(-1, kind="stable").argsort(-1)
            paths = np.take_along_axis(interpolate(GRID, TAU, q[t]), rank, axis=-1)
            predicted[key][ix] = timing(paths).mean(2)
    weather_name = "confirm" if earlier else "test"
    with np.load(V2 / f"inputs/temperature_{weather_name}_d01.npz") as z:
        temp = z["past"].reshape(-1, 48, 77).astype(float)
    hist = (date >= "2023-06-01") & (date < start) & ~clock
    afternoon = temp[:, 24:36].mean(1)
    morning = temp[:, 16:24].mean(1)
    hot = afternoon[day, site] > np.quantile(afternoon[hist], 0.9, axis=0)[site]
    cold = morning[day, site] < np.quantile(morning[hist], 0.1, axis=0)[site]
    groups = {
        "all": np.ones(len(sub), bool),
        "high peak": high,
        "hot afternoon": hot,
        "cold morning": cold,
    }
    suffix = "_earlier" if earlier else ""
    target = (
        pd.read_csv(BASE / f"checks/time_forecasts{suffix}.csv")
        .query("group=='acute'")
        .set_index(["weather", "model"])
    )
    for model, p in predicted.items():
        np.testing.assert_allclose(p.sum(1), 1)
        assert np.isfinite(p).all()
        for label, idx in groups.items():
            if label == "high peak" or (label, model) not in target.index:
                continue
            tst = target.loc[(label, model)]
            scores = score(p[idx], truth[idx])
            check = pd.Series(scores).groupby(site[idx]).mean().mean()
            np.testing.assert_allclose(check, tst.time_crps_h, atol=1e-12, rtol=0)
            assert idx.sum() == tst.n
            validation.append(
                dict(
                    period=period,
                    model=model,
                    sample=label,
                    records=idx.sum(),
                    time_crps=check,
                    archived=tst.time_crps_h,
                )
            )
    print(
        period,
        sub.day.min(),
        sub.day.max(),
        min(nhistory),
        max(nhistory),
        sum(nhistory),
        flush=True,
    )
    return period, sub, predicted, truth, groups


def mass(p, hours):
    prefix = np.pad(np.cumsum(p, axis=1), ((0, 0), (1, 0)))
    s = hours * 2
    z = prefix[:, s:] - prefix[:, :-s]
    assert z.shape == (len(p), 49 - s)
    return z


def windows(p, hours, rule):
    z = mass(p, hours)
    ok = np.isclose(z, z.max(1, keepdims=True), rtol=0, atol=1e-12)
    if rule == "uniform":
        return ok / ok.sum(1, keepdims=True)
    if rule == "earliest":
        selected = ok.argmax(1)
    if rule == "latest":
        selected = z.shape[1] - 1 - ok[:, ::-1].argmax(1)
    return np.eye(z.shape[1])[selected]


def evaluate(period, sub, predicted, truth, groups, hours, rule):
    observed = mass(truth, hours)
    fixed = np.zeros_like(observed)
    fixed[:, 20 - hours] = 1
    dist = {START if hours == 4 else "fixed centred at 10:00": fixed}
    dist.update({k: windows(p, hours, rule) for k, p in predicted.items()})
    rewards = {k: (observed * v).sum(1) * 100 for k, v in dist.items()}
    if hours == 4 and rule == "uniform":
        np.testing.assert_allclose(rewards[START], 100 * truth[:, 16:24].sum(1))
        # Verify the choice against an independent enumeration of all starts.
        for key, p in predicted.items():
            direct = np.column_stack([p[:, i : i + 8].sum(1) for i in range(41)])
            np.testing.assert_allclose(
                (direct * dist[key]).sum(1), direct.max(1), atol=1e-12, rtol=0
            )
    site = sub.j.to_numpy()
    day = sub.slotday.to_numpy()
    block = day // 14
    nb = int(block.max()) + 1
    w = np.random.default_rng(413).exponential(size=(N, nb))
    if rule == "uniform":
        for model, x in dist.items():
            assert np.all((x >= 0) & (x <= 1))
            np.testing.assert_allclose(x.sum(1), 1)
            result = pd.DataFrame(x).groupby(site).mean().mean().to_numpy()
            np.testing.assert_allclose(result.sum(), 1)
            for i, prob in enumerate(result):
                choices.append(
                    dict(
                        period=period,
                        hours=hours,
                        model=model,
                        start=f"{i // 2:02d}:{(i % 2) * 30:02d}",
                        pct=prob * 100,
                    )
                )
    for sample, take in groups.items():
        ids, idx = np.unique(site[take], return_inverse=True)
        index = block[take] * len(ids) + idx

        def table(z, take=take, index=index, ids=ids):
            return np.bincount(index, weights=z[take], minlength=nb * len(ids)).reshape(nb, -1)

        count = table(np.ones(len(sub)))
        tr = pd.factorize(r.trust.to_numpy()[ids])[0]
        wt = np.random.default_rng(1324).exponential(size=(N, tr.max() + 1))[:, tr]
        meta = dict(
            period=period,
            hours=hours,
            tie_rule=rule,
            sample=sample,
            records=take.sum(),
            dates=np.unique(day[take]).size,
            blocks=(count.sum(1) > 0).sum(),
            hospitals=len(ids),
            trusts=tr.max() + 1,
            min_n=count.sum(0).min(),
            max_n=count.sum(0).max(),
        )
        denominator = w @ count
        scores = {}
        for model, p in rewards.items():
            tab = table(p)
            z = tab.sum(0) / count.sum(0)
            boot = (w @ tab) / denominator
            joint = (boot * wt).sum(1) / wt.sum(1)
            lo, hi = np.quantile(joint, [0.025, 0.975])
            tie = (dist[model] > 0).sum(1) > 1
            flat.append(
                dict(
                    **meta,
                    model=model,
                    captured=z.mean(),
                    lo=lo,
                    hi=hi,
                    pooled=p[take].mean(),
                    tied_windows=tie[take].sum(),
                )
            )
            scores[model] = (z, boot.mean(1), joint, tab)
        for model, (z, boot, joint, tab) in scores.items():
            if model == ISSUED:
                continue
            u, v, a, raw = scores[ISSUED]
            lo, hi = np.quantile(a - joint, [0.025, 0.975])
            clo, chi = np.quantile(v - boot, [0.025, 0.975])
            omit = count.sum(0) - count
            good = (omit > 0).all(1) & (count.sum(1) > 0)
            order = raw - tab
            pooled = ((w @ order) * wt).sum(1) / (denominator * wt).sum(1)
            pooled_lo, pooled_hi = np.quantile(pooled, [0.025, 0.975])
            db = ((order.sum(0) - order[good]) / omit[good]).mean(1)
            dt = np.array([(u - z)[tr != k].mean() for k in np.unique(tr)])
            pairs.append(
                dict(
                    **meta,
                    baseline=model,
                    baseline_pct=z.mean(),
                    issued_pct=u.mean(),
                    gain_pp=(u - z).mean(),
                    joint_lo=lo,
                    joint_hi=hi,
                    pooled_gain=order.sum() / count.sum(),
                    pooled_lo=pooled_lo,
                    pooled_hi=pooled_hi,
                    block_lo=clo,
                    block_hi=chi,
                    hospitals_better=((u - z) > 1e-9).sum(),
                    hospitals_tied=(np.abs(u - z) < 1e-9).sum(),
                    omitted_blocks=len(db),
                    omit_block_min=db.min() if len(db) else np.nan,
                    omit_block_max=db.max() if len(db) else np.nan,
                    omit_trust_min=dt.min(),
                    omit_trust_max=dt.max(),
                )
            )
        if hours == 4 and rule == "uniform":
            print(meta, flush=True)
            print(
                pd.DataFrame(pairs[-(len(rewards) - 1) :])[
                    [
                        "baseline",
                        "baseline_pct",
                        "issued_pct",
                        "gain_pp",
                        "joint_lo",
                        "joint_hi",
                        "hospitals_better",
                    ]
                ]
                .round(2)
                .to_string(index=False),
                flush=True,
            )


if __name__ == "__main__":
    for early in (False, True):
        data = assemble(early)
        for h in (4, 2, 6):
            for tie in ("uniform", "earliest", "latest") if h == 4 else ("uniform",):
                evaluate(*data, h, tie)
    for key, rows in [
        ("capture", flat),
        ("pairs", pairs),
        ("checks", validation),
        ("start_times", choices),
    ]:
        pd.DataFrame(rows).to_csv(HERE / (key + ".csv"), index=False, float_format="%.10g")
