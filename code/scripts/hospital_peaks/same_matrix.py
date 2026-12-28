"""Main-text results that came from the separate next-day test, from the seven-day test instead.

One matrix: 77 sites, one issue per day at 16:30, 31 March 2025 to 7 May 2026, the same weather
input as the models. The "next day" is the first complete local date of each forecast (7.5-31.5 h).
Every threshold, reaction and fixed schedule uses only the estimation period (1 June 2023 to
30 January 2025). No model is fitted. Writes aggregates to figure_agent/current/same_matrix/.

    CUDA_VISIBLE_DEVICES= .venv/bin/python code/scripts/hospital_peaks/same_matrix.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_rolling"))
from cadence_scores import path_for  # noqa: E402
from grid import PRIV, P, load  # noqa: E402

OUT = ROOT / "results/experiments/clinical_review/profiles/figure_agent/current/same_matrix"
QUANTILES = Path("/dev/shm/sense-extremes-1018/peak_time")
DRAWS = 3999
a = load("main")
N = len(a["scale"])
issues = a["anchors"]
first = (issues + 15) // 48  # first complete local date
assert ((issues + 15) % 48 == 0).all() and len(issues) == 399
y = a["y"].reshape(-1, 48, N).transpose(0, 2, 1).astype(float)
clock = a["clock_change"][::48].astype(bool)
holiday = a["holiday"][::48] > 0
weekday = a["weekday"][::48].astype(int)
wall = a["wall"][::48].astype("datetime64[ns]").astype("datetime64[M]").astype(int)
start, end, *_, t0, t1 = a["split"] // 48
est = np.arange(len(clock))
est = (est >= start) & (est < end) & ~clock
test = np.zeros(len(clock), bool)
test[first] = True
full = np.isfinite(y).all(2) & ~clock[:, None]
block = (issues - issues[0]) // (48 * 14)
B = block.max() + 1
of_day = np.full(len(clock), -1)
of_day[first] = block
W = np.random.default_rng(20261221).exponential(size=(DRAWS, B))
trust = a["trust"]
WT = np.random.default_rng(1324).exponential(size=(DRAWS, trust.max() + 1))
out = {}


def temperature():
    """Half-hourly local temperature for each date from the 00 UTC run of the day before."""
    with np.load(PRIV / "main_weather.npz") as f:
        z = f["temp"]
    slot = ((a["utc"] - a["wall"][0]) // 1_800_000_000_000).astype(int)
    run = np.repeat(np.arange(len(clock)) - 1, 48)
    step = slot - 48 * run
    left, right = step // 12, (step + 11) // 12
    r = run.clip(min=0)
    v = z[r, :, left] + (z[r, :, right] - z[r, :, left]) * ((step % 12) / 12)[:, None]
    v[run < 0] = np.nan
    return v.reshape(-1, 48, N).transpose(0, 2, 1)


temp = temperature()
assert np.isfinite(temp[est | test]).all()


def tails(slots=slice(None)):
    v = temp[..., slots].mean(2)
    lo, hi = np.quantile(v[est], [0.1, 0.9], axis=0)
    return v < lo, v > hi, (v >= lo) & (v <= hi)


def crps(key, leads=slice(15, 63)):
    x = np.empty((len(issues), N, 336), "f")
    for i, b in enumerate(issues):
        with np.load(path_for(key, b, 0)) as f:
            np.testing.assert_array_equal(f["split"], a["split"])
            x[i] = f["crps"]
    return x[..., leads].astype(float)


def mean(num, den):
    """Site means of a block table, equal site weights, with draws of common block weights."""
    use = den.sum(0) > 0
    sites = num.sum(0)[use] / den.sum(0)[use]
    with np.errstate(invalid="ignore"):
        s = np.nanmean((W @ num[:, use]) / (W @ den[:, use]), 1)
    return sites, np.quantile(s, [0.025, 0.975])


def table(value, count, days):
    num, den = np.zeros((B, N)), np.zeros((B, N))
    np.add.at(num, block, np.where(days, value, 0))
    np.add.at(den, block, np.where(days, count, 0))
    return num, den


def record(name, est_, ci, **more):
    out[name] = dict(estimate=float(est_), lo=float(ci[0]), hi=float(ci[1]), **more)
    print(f"{name:42s} {est_:8.2f} [{ci[0]:.2f}, {ci[1]:.2f}]", more, flush=True)


cal, tmp, met = crps("flag"), crps("temperature"), crps("large")
n = np.isfinite(cal).sum(2)
assert (np.isfinite(cal) == np.isfinite(tmp)).all() and (np.isfinite(cal) == np.isfinite(met)).all()
gain = 100 * np.nansum(cal - tmp, 2)
cold, hot, mild = tails()


def spells():
    record(
        "all days",
        *[f(x) for f, x in zip((np.mean, list), mean(*table(gain, n, True)), strict=True)],
    )
    for name, m in [("moderate days", mild), ("cold spells", cold), ("hot spells", hot)]:
        if "spells" in name:
            m = m & test[:, None]  # clock changes and the end of the test stop a spell
            run = np.zeros_like(m)
            count = 0
            for s in range(N):
                e = np.flatnonzero(np.diff(np.r_[False, m[:, s], False])).reshape(-1, 2)
                for i, j in e[e[:, 1] - e[:, 0] >= 3]:
                    run[i:j, s] = True
                    count += 1
            m = run
        num, den = table(gain, n, m[first])
        sites, ci = mean(num, den)
        big = den.sum(1).argmax()
        keep = np.arange(B) != big
        rest = den[keep].sum(0) > 0
        record(
            name, sites.mean(), ci, sites=len(sites), site_days=int((m[first] & (n > 0)).sum()),
            dates=int((m[first] & (n > 0)).any(1).sum()), blocks=int((den.sum(1) > 0).sum()),
            largest_block_share=float(den[big].sum() / den.sum()),
            without_largest=float((num[keep].sum(0)[rest] / den[keep].sum(0)[rest]).mean()),
        )  # fmt: skip


def reactions():
    """Demand on cold or hot days against nearby moderate days, estimation period only."""
    daily = y.sum(2)
    ok = full & est[:, None] & ~holiday[:, None]
    react = {}
    for name, m in [("cold", cold), ("hot", hot)]:
        d, s = np.nonzero(m & ok)
        step = np.arange(7, 29, 7)
        good = mild & ok
        prev = np.max(np.where(good[d[:, None] - step, s[:, None]], d[:, None] - step, -1), 1)
        after = np.min(np.where(good[d[:, None] + step, s[:, None]], d[:, None] + step, 9999), 1)
        u = (prev >= 0) & (after < 9999)
        d, s, prev, after = d[u], s[u], prev[u], after[u]
        w = (after - d) / (after - prev)
        base = w * daily[prev, s] + (1 - w) * daily[after, s]
        k = np.bincount(s, minlength=N)
        r = 100 * (np.bincount(s, daily[d, s], N) / np.bincount(s, base, N).clip(1e-9) - 1)
        react[name] = np.where(k >= 5, r, np.nan)
    later = {}
    for name, m in [("cold", cold), ("hot", hot)]:
        num, den = table(gain, n, m[first])
        with np.errstate(invalid="ignore"):
            later[name] = num.sum(0) / den.sum(0)
    ok = np.isfinite([*react.values(), *later.values()]).all(0)
    rng = np.random.default_rng(413)
    groups = [np.flatnonzero(ok & (trust == t)) for t in range(trust.max() + 1)]
    pick = [
        np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        for _ in range(DRAWS)
    ]
    for day in later:
        rho = {}
        for r in react:
            v = np.array([spearmanr(react[r][i], later[day][i])[0] for i in pick])
            rho[r] = v
            record(f"reaction to {r}, gain on {day} days", spearmanr(react[r][ok], later[day][ok])[0],
                   np.quantile(v, [0.025, 0.975]), sites=int(ok.sum()))  # fmt: skip
        other = "hot" if day == "cold" else "cold"
        record(f"same minus opposite, {day} days",
               out[f"reaction to {day}, gain on {day} days"]["estimate"] - out[f"reaction to {other}, gain on {day} days"]["estimate"],
               np.quantile(rho[day] - rho[other], [0.025, 0.975]))  # fmt: skip


def bank_holidays():
    """Value of the indicator against the earlier weekend decrease of each site."""
    hours = slice(16, 36)
    hist = a["y"].astype(float)
    slot, wd, hd = a["slot"], a["weekday"], a["holiday"] > 0
    period = {}
    for leads, name in [(slice(0, 48), "first 24 hours"), (slice(15, 63), "complete date")]:
        m, f = crps("large", leads), crps("flag", leads)
        target = (issues[:, None] + np.arange(leads.start, leads.stop)).clip(max=len(hist) - 1)
        days = np.flatnonzero(
            holiday
            & (weekday < 5)
            & (np.arange(len(holiday)) >= t0)
            & (np.arange(len(holiday)) < t1)
        )
        assert len(days) == 11
        X, D, H, S = [], [], [], []
        for h in days:
            num, den = np.zeros(N), np.zeros(N)
            for i in np.flatnonzero((target // 48 == h).any(1)):
                k = target[i] // 48 == h
                num += np.nansum(m[i][:, k] - f[i][:, k], 1)
                den += np.isfinite(m[i][:, k]).sum(1)
            u = 48 * (h - 1) + 33
            w = np.arange(u - 84 * 48, u)
            day = (slot[w] >= hours.start) & (slot[w] < hours.stop)
            we, wk = w[day & (wd[w] >= 5)], w[day & (wd[w] < 5) & ~hd[w]]
            enough = (
                (np.isfinite(hist[we]).sum(0) >= 40)
                & (np.isfinite(hist[wk]).sum(0) >= 100)
                & (den > 0)
            )
            x = 100 * (1 - np.nanmean(hist[we], 0) / np.nanmean(hist[wk], 0))
            X += list(x[enough])
            D += list(100 * num[enough] / den[enough])
            H += [h] * enough.sum()
            S += list(np.flatnonzero(enough))
            period.setdefault(h, h)
        X, D, H = np.array(X), np.array(D), np.array(H)
        # Christmas with New Year and Good Friday with Easter Monday form one period each.
        cut = np.flatnonzero(np.diff(days) > 10) + 1
        label = {h: g for g, part in enumerate(np.split(days, cut)) for h in part}
        g = np.array([label[h] for h in H])
        idx = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
        rng = np.random.default_rng(413)
        b = []
        for _ in range(DRAWS):
            i = np.concatenate([idx[k] for k in rng.integers(len(idx), size=len(idx))])
            b.append(10 * np.polyfit(X[i], D[i], 1)[0])
        record(f"holiday slope per 10 points, {name}", 10 * np.polyfit(X, D, 1)[0], np.quantile(b, [0.025, 0.975]),
               holidays=11, periods=len(idx), records=len(X), mean_decrease=float(np.mean([D[H == h].mean() for h in days])))  # fmt: skip


def timing(x):
    s = x == x.max(1, keepdims=True)
    return s / s.sum(1, keepdims=True)


def pooled(diff, d, s):
    """Hospital means with trust and 14-day block weights."""
    ids, j = np.unique(s, return_inverse=True)
    num, den = np.zeros((B, len(ids))), np.zeros((B, len(ids)))
    np.add.at(num, (of_day[d], j), diff)
    np.add.at(den, (of_day[d], j), 1)
    wt = WT[:, trust[ids]]
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (W @ num) / (W @ den)
    return (num.sum(0) / den.sum(0)), np.quantile((v * wt).sum(1) / wt.sum(1), [0.025, 0.975])


def peak_time():
    acute = np.flatnonzero(a["service"] == 0)
    noon = {"hot afternoon": (slice(24, 36), 1), "cold morning": (slice(16, 24), 0)}
    ordinary = test & ~holiday
    share = {}
    for name, (slots, k) in noon.items():
        t = tails(slots)
        ev, mid = t[k], t[2]
        dd, ss, act, ctl = [], [], [], []
        eligible = 0
        for s in acute:
            use = ordinary & full[:, s]
            p = np.zeros(len(use))
            p[use] = timing(y[use, s])[:, slots].sum(1)
            for d in np.flatnonzero(use & ev[:, s]):
                eligible += 1
                like = use & mid[:, s] & (wall == wall[d]) & (weekday == weekday[d])
                if like.any():
                    dd.append(d)
                    ss.append(s)
                    act.append(p[d])
                    ctl.append(p[like].mean())
        dd, ss, act, ctl = map(np.array, (dd, ss, act, ctl))
        sites, ci = pooled(100 * (act - ctl), dd, ss)
        lev = [100 * np.mean([v[ss == s].mean() for s in np.unique(ss)]) for v in (act, ctl)]
        record(f"{name}: peaks in these hours", sites.mean(), ci, with_event=lev[0], moderate=lev[1],
               matched=len(dd), eligible=eligible, blocks=len(np.unique(of_day[dd])), hospitals=len(np.unique(ss)))  # fmt: skip
        share[name] = ev
    # Four hours chosen for the next day, 28 earlier complete dates of forecast errors.
    q = {}
    for key in ("temperature", "flag"):
        z = [np.load(QUANTILES / f"{key}_{b}.npz") for b in issues]
        np.testing.assert_array_equal(z[0]["p"], P)
        np.testing.assert_array_equal(z[0]["sites"], acute)
        q[key] = np.stack([f["q"] for f in z]).astype(float)  # issue, hospital, half-hour, level
    k10, k50, k90 = (int(np.abs(P - v).argmin()) for v in (0.1, 0.5, 0.9))
    grid = (np.arange(28) + 0.5) / 28
    hit = {k: [] for k in ("forecast", "calendar", "fixed", "morning")}
    D, S, high = [], [], []
    for i, s in enumerate(acute):
        past = np.flatnonzero(est & full[:, s])
        fixed = timing(y[past, s]).mean(0)
        limit = np.quantile(y[past, s].max(1), 0.9)
        good = np.flatnonzero(full[first, s] & a["ok"][issues, s])
        d = first[good]
        for r in range(28, len(good)):
            don = good[(d <= d[r] - 2)][-28:]
            if len(don) < 28:
                continue
            truth = timing(y[None, d[r], s])[0]
            choose = {"fixed": fixed}
            for key, name in [("temperature", "forecast"), ("flag", "calendar")]:
                f = q[key][:, i]
                e = (y[first[don], s] - f[don, :, k50]) / np.maximum(
                    0.01 * a["scale"][s], f[don, :, k90] - f[don, :, k10]
                )
                rank = e.argsort(0, kind="stable").argsort(0)
                now = np.maximum(f[good[r]], 0)
                path = np.stack([np.interp(grid[rank[:, h]], P, now[h]) for h in range(48)], 1)
                choose[name] = timing(path).mean(0)
            for name, p in choose.items():
                m = np.convolve(p, np.ones(8), "valid")
                w = np.isclose(m, m.max(), rtol=0, atol=1e-12)
                hit[name].append((np.convolve(truth, np.ones(8), "valid") * w / w.sum()).sum())
            hit["morning"].append(truth[16:24].sum())
            D.append(d[r])
            S.append(s)
            high.append(y[d[r], s].max() > limit)
    D, S, high = map(np.array, (D, S, high))
    hit = {k: 100 * np.array(v) for k, v in hit.items()}
    for group, m in [
        ("all days", np.ones(len(D), bool)),
        ("hot afternoons", share["hot afternoon"][D, S]),
        ("high peaks", high),
    ]:
        for ref in ("fixed", "calendar", "morning"):
            sites, ci = pooled((hit["forecast"] - hit[ref])[m], D[m], S[m])
            lev = [
                np.mean([hit[k][m & (S == s)].mean() for s in np.unique(S[m])])
                for k in ("forecast", ref)
            ]
            record(f"four hours, {group}: forecast - {ref}", sites.mean(), ci, forecast=lev[0], reference=lev[1],
                   records=int(m.sum()), dates=len(np.unique(D[m])), hospitals=len(sites), better=int((sites > 1e-9).sum()),
                   blocks=len(np.unique(of_day[D[m]])), first=str(a["wall"][48 * D.min()].astype("datetime64[ns]"))[:10])  # fmt: skip


if __name__ == "__main__":
    spells()
    reactions()
    bank_holidays()
    if len(list(QUANTILES.glob("*[0-9].npz"))) == 2 * len(issues):
        peak_time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=1))
