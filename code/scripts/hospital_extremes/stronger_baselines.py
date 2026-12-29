"""LightGBM and kernel density with settings chosen on February and March 2025, scored in the test of Table 1.
Plan: scenarios/article_short/BASELINES.md. The published code (hospital_rolling) is imported and not changed.

    python stronger_baselines.py check uni|calendar|control        published settings again, to compare with the stored scores
    python stronger_baselines.py choose uni|calendar|control       LightGBM: scores of the grid in the validation period
    python stronger_baselines.py quantiles uni|calendar|control    nine quantile models with the chosen size, same period
    python stronger_baselines.py choose_kde
    python stronger_baselines.py test ARM [--part K/N] [--size S]  forecasts of the test with the chosen settings (ARM kde: kernel density)
    python stronger_baselines.py report [published]                scores with intervals and paired changes, written to private/baselines
"""

import itertools
import json
import os
import sys
import time

import numpy as np
from scenario_base import HOME, RAM, ROOT

sys.path.insert(0, str(ROOT / "code/scripts/hospital_hierarchy"))
import lightgbm as lgb  # noqa: E402
from fast_trees import Forest  # noqa: E402
from grid import P  # noqa: E402
from models import Fit, bins, calibrate, dataset, design, sample  # noqa: E402
from numba import njit, prange  # noqa: E402
from scipy.stats import norm  # noqa: E402
from verify import exact  # noqa: E402

OUT = RAM / "baselines"
THREADS = int(os.environ.get("OMP_NUM_THREADS", 3))
SIZES = {
    "small": (90, 31, 0.085, 320000),
    "middle": (400, 63, 0.05, 1000000),
    "large": (1000, 127, 0.05, 1000000),
}
QUANTILES = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
KNOTS = [(1, 16), (1, 20), (-1, 12), (-1, 4)]
WEATHER = lambda arm: arm not in ("uni", "calendar", "visit0")  # noqa: E731


@njit(parallel=True, cache=True)
def crps_of(q, p, y, thresh):
    """CRPS and its part above the threshold for each row."""
    out = np.empty((len(y), 2))
    for i in prange(len(y)):
        if np.isfinite(y[i]):
            a, b, _ = exact(q[i], p, y[i], thresh[i])
            out[i, 0], out[i, 1] = a, b
        else:
            out[i] = np.nan
    return out


def data(visit=False):
    from fitted_nodes import rich_design

    rich_design()
    a = dataset(visit, long=True)
    n = len(a["scale"])
    T = a["w"]["temp"]
    from frozen import values

    slots = np.arange(len(a["hist"]))
    view = dict(wall=a["wall"], slotutc=a["utcslot"], cov=dict(temp=T))
    past = np.nan_to_num(values(view, "temp", slots, (a["utcslot"] - 16) // 48), nan=10.0)

    def mean(z, k):  # mean of the k half-hours before each half-hour
        c, w = np.vstack([np.zeros((1, n)), z.cumsum(0, dtype=float)]), np.zeros_like(z)
        w[k:] = (c[k:-1] - c[: -k - 1]) / k
        return w

    day = past.copy()
    day[48:] = mean(past, 48)[48:]
    a["temp_week"] = mean(past, 336)
    a["degrees_week"] = [mean(np.maximum(s * (day - k), 0), 336) for s, k in KNOTS]
    return a


def around(a, u, j, t):
    """Mean temperature of the 24 hours around the target, from the forecast issued before u."""
    T, run = a["w"]["temp"], a["run"][u]
    step, first = a["utcslot"][t] - 48 * run, a["utcslot"][u] - 48 * run
    out = 0
    for shift, w in [(-24, 0.125), (-12, 0.25), (0, 0.25), (12, 0.25), (24, 0.125)]:
        s = np.clip(step + shift, first, 12 * (T.shape[2] - 1))
        lo, hi = s // 12, (s + 11) // 12
        c = T[run, j, lo]
        out = out + w * (c + (T[run, j, hi] - c) * (s % 12) / 12)
    return out


def inputs(a, u, j, t, arm, site, more):
    d = design(a, u, j, t, arm)
    if site:
        d = {"site": j, **d}
    if more:
        m = around(a, u, j, t)
        d.update(mean24=m, mean24_change=m - a["temp_week"][u, j])
        for (s, k), w in zip(KNOTS, a["degrees_week"], strict=True):
            d[f"degrees_{s * k}"] = np.maximum(s * (m - k), 0) - w[u, j]
    return np.column_stack(list(d.values())).astype("f")


def fit(x, y, size, site, quantile=None):
    trees, leaves, rate, _ = SIZES[size]
    p = dict(
        objective="regression_l1",
        num_leaves=leaves,
        learning_rate=rate,
        min_data_in_leaf=100,
        num_threads=THREADS,
        verbosity=-1,
        seed=342,
        force_col_wise=True,
    )
    if quantile is not None:
        p.update(objective="quantile", alpha=quantile)
    return lgb.train(
        p,
        lgb.Dataset(x, label=y, categorical_feature=[0] if site else "auto"),
        num_boost_round=trees,
    )


def issues(a, first, last):
    """Daily issues at 16:30 with all seven days inside the period."""
    b = np.arange(first, last)
    return b[(b % 48 == 33) & (b + 336 <= last)]


def rows(a, b):
    n = len(a["scale"])
    g, j, h = np.indices((len(b), n, 336)).reshape(3, -1)
    u = b[g]
    t = np.minimum(u + h, a["split"][-1] - 1)
    return u, j, t


def truth(a, u, j, t):
    y = a["y"][t, j] / a["scale"][j]
    return np.where((a["clock"][u - 1] == a["clock"][t]) & a["ok"][u, j], y, np.nan)


def site_mean(v, j, n):
    k = np.isfinite(v)
    c = np.bincount(j[k], minlength=n)
    return 100 * np.nanmean(
        np.where(c > 0, np.bincount(j[k], v[k], minlength=n) / np.maximum(c, 1), np.nan)
    )


def limit(a):
    tr, te = a["split"][:2]
    return np.nanquantile(a["y"][tr:te], 0.95, axis=0) / a["scale"]


def period(a):
    """Rows of the validation period, their readings and the month of the target."""
    tr, te, val, ve = a["split"][:4]
    u, j, t = rows(a, issues(a, val, ve))
    y = truth(a, u, j, t)
    keep = np.isfinite(y)
    return u[keep], j[keep], t[keep], y[keep], a["month"][t[keep]]


def training(a, size):
    tr, te = a["split"][:2]
    u, j, t = sample(a, tr, te, SIZES[size][3], 20261)
    return (u, j, t), a["y"][t, j] / a["week"][u, j]


def record(name, **values):
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(OUT / f"{name}.jsonl", "a") as f:
        f.write(json.dumps(values) + "\n")
    print(values, flush=True)


def choose(arm):
    a = data()
    n = len(a["scale"])
    u, j, t, y, month = period(a)
    ratio = a["week"][u, j] / a["scale"][j]
    lim, lead = limit(a)[j].astype(float), bins(a, u, j, t)
    done = {(r["size"], r["site"], r["more"]) for r in read(f"choose_{arm}")}
    for size, site, more in itertools.product(SIZES, (0, 1), (0, 1) if WEATHER(arm) else (0,)):
        if (size, site, more) in done:
            continue
        tic = time.time()
        ix, target = training(a, size)
        m = fit(inputs(a, *ix, arm, site, more), target, size, site)
        point = m.predict(inputs(a, u, j, t, arm, site, more), num_threads=THREADS)
        e, q = y / ratio - point, np.empty((len(y), len(P)), "f")
        for k in np.unique(month):  # errors of one month for the other
            q[month == k] = calibrate(
                (u[month != k], j[month != k], t[month != k]), e[month != k], n, True
            )[j[month == k], lead[month == k]]
        q = np.maximum((q + point[:, None]) * ratio[:, None], 0).astype("f")
        s = crps_of(q, P, y, lim)
        record(
            f"choose_{arm}",
            arm=arm,
            size=size,
            site=site,
            more=more,
            crps=site_mean(s[:, 0], j, n),
            mae=site_mean(np.abs(e * ratio), j, n),
            seconds=round(time.time() - tic),
        )


def spread(z):
    """All 103 levels from the nine quantiles: linear between them on the normal scale, last slope beyond them."""
    z = np.sort(z, 1)
    g, x = norm.ppf(QUANTILES), norm.ppf(P)
    k = np.clip(np.searchsorted(g, x) - 1, 0, len(g) - 2)
    w = (x - g[k]) / (g[k + 1] - g[k])
    return (z[:, k] + (z[:, k + 1] - z[:, k]) * w).astype("f")


def read(name):
    f = OUT / f"{name}.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def best(arm):
    """Choice for the inputs; further weather, clinical data and visits take the choice for the temperature forecast."""
    key = arm if arm in ("uni", "calendar") else "control"
    r = min(read(f"choose_{key}"), key=lambda r: r["crps"])
    q = read(f"quantiles_{key}")
    return r["size"], r["site"], r["more"], bool(q) and q[-1]["crps"] < r["crps"]


def quantiles(arm):
    a = data()
    n = len(a["scale"])
    size, site, more, _ = best(arm)
    u, j, t, y, _ = period(a)
    tic, (ix, target) = time.time(), training(a, size)
    x, z = inputs(a, *ix, arm, site, more), inputs(a, u, j, t, arm, site, more)
    q = np.column_stack(
        [fit(x, target, size, site, k).predict(z, num_threads=THREADS) for k in QUANTILES]
    )
    q = np.maximum(spread(q) * (a["week"][u, j] / a["scale"][j])[:, None], 0).astype("f")
    s = crps_of(q, P, y, limit(a)[j].astype(float))
    record(
        f"quantiles_{arm}",
        arm=arm,
        size=size,
        site=site,
        more=more,
        crps=site_mean(s[:, 0], j, n),
        seconds=round(time.time() - tic),
    )


class Trees:
    """The chosen LightGBM with the interface of the published one."""

    def __init__(self, a, arm, setting=None):
        self.a, self.arm = a, arm
        size, self.site, self.more, self.direct = setting or best(arm)
        ix, target = training(a, size)
        x = inputs(a, *ix, arm, self.site, self.more)
        if self.direct:
            self.m = [fit(x, target, size, self.site, k) for k in QUANTILES]
        else:
            self.m = [fit(x, target, size, self.site)]
            val, ve = a["split"][2:4]
            v = sample(a, val, ve, 220000, 20262)
            e = a["y"][v[2], v[1]] / a["week"][v[0], v[1]] - self.m[0].predict(
                inputs(a, *v, arm, self.site, self.more), num_threads=THREADS
            )
            self.q = calibrate(v, e, len(a["scale"]), True)
        self.forest = Forest(self.m)

    def forecast(self, b, offsets=(0,)):
        a = self.a
        u, j, t = rows(a, np.array([b]))
        x = inputs(a, u, j, t, self.arm, self.site, self.more)
        z = self.forest.predict(x)  # equal to Booster.predict, faster
        z = spread(z) if self.direct else z + self.q[j, bins(a, u, j, t)]
        q = np.maximum(z * (a["week"][u, j] / a["scale"][j])[:, None], 0).astype("f")
        return q.reshape(1, len(a["scale"]), 336, len(P))


# ---------------------------------------------------------------- kernel density
FIRST, STEP = (
    np.log(0.02),
    0.01,
)  # grid of 700 steps for demand relative to the week before, 0.02 to 21


@njit(cache=True)
def mixture(y, week, kind, u, j, t, lam, kappa, rho, half, g, p, first, step, out):
    """Quantiles (relative to the week before issue) of a weighted Gaussian mixture on the logarithmic scale, for one half-hour."""
    size = 700
    lead, slot, day = t - u, t % 48, t // 48
    c, total = np.zeros(size + 2 * half), 0.0
    for attempt in range(2):
        ka, rh = (kappa, rho) if attempt == 0 else (1.0, 1.0)
        for back in range(1, 372):
            d = day - back
            w = lam ** (back / 7) * (1.0 if kind[d] == kind[day] else ka)
            for near in range(-1, 2):
                ww, at = w * (1.0 if near == 0 else rh), d * 48 + slot + near
                if ww <= 0 or slot + near < 0 or slot + near > 47 or at >= u or at - lead < 336:
                    continue
                v = y[at, j]
                if not np.isfinite(v):
                    continue
                z = np.log(max(v / week[at - lead, j], 0.0201))
                x = min(max((z - first) / step, 0.0), size - 1.001)
                b = int(x)
                c[half + b] += ww * (1 - x + b)
                c[half + b + 1] += ww * (x - b)
                total += ww
        if total > 0:
            break
    if total <= 0:
        out[:] = 1.0
        return
    cum, so_far = np.empty(size), 0.0
    for b in range(size):
        so_far += (c[b : b + 2 * half + 1] * g).sum()
        cum[b] = so_far
    b = 0
    for m in range(len(p)):
        goal = p[m] * so_far
        while b < size - 1 and cum[b] < goal:
            b += 1
        low = cum[b - 1] if b > 0 else 0.0
        share = (goal - low) / (cum[b] - low) if cum[b] > low else 1.0
        out[m] = np.exp(first + (b - 0.5 + share) * step)


@njit(parallel=True, cache=True)
def density(y, week, kind, u, j, t, lam, kappa, rho, width, p, first, step):
    half = int(np.ceil(4 * width / step))
    g = np.exp(-0.5 * (np.arange(-half, half + 1) * step / width) ** 2)
    g = g / g.sum()
    out = np.empty((len(u), len(p)), np.float32)
    for i in prange(len(u)):
        mixture(y, week, kind, u[i], j[i], t[i], lam, kappa, rho, half, g, p, first, step, out[i])
    return out


def day_kind(a):
    w = a["weekday"][::48]
    return np.where(w < 5, 0, w - 4).astype(np.int64)


def kde_quantiles(a, u, j, t, setting):
    lam, kappa, rho, width = setting
    r = density(
        a["y"].astype(float),
        a["week"].astype(float),
        day_kind(a),
        u,
        j,
        t,
        lam,
        kappa,
        rho,
        width,
        P,
        FIRST,
        STEP,
    )
    return np.maximum(r * (a["week"][u, j] / a["scale"][j])[:, None], 0).astype("f")


def choose_kde():
    a = data()
    n = len(a["scale"])
    b = issues(a, *a["split"][2:4])[::4]
    u, j, t = rows(a, b)
    y = truth(a, u, j, t)
    k = np.isfinite(y) & (np.arange(len(y)) % 4 == 0)
    u, j, t, y = u[k], j[k], t[k], y[k]
    lim, lead = limit(a)[j].astype(float), (t - u) // 48
    done = {tuple(r["setting"]) for r in read("choose_kde")}
    for s in itertools.product(
        (0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0),
        (0.0, 0.1, 0.3),
        (0.0, 0.5),
        (0.02, 0.04, 0.06, 0.09, 0.13),
    ):
        if s in done:
            continue
        tic = time.time()
        c = crps_of(kde_quantiles(a, u, j, t, s), P, y, lim)[:, 0]
        record(
            "choose_kde",
            setting=s,
            crps=[site_mean(c[lead == d], j[lead == d], n) for d in range(7)],
            seconds=round(time.time() - tic, 1),
        )


class Density:
    def __init__(self, a, *_):
        r = read("choose_kde")
        self.a = a
        self.settings = [min(r, key=lambda x: x["crps"][d])["setting"] for d in range(7)]
        print("kernel density settings by day", self.settings, flush=True)

    def forecast(self, b, offsets=(0,)):
        a = self.a
        u, j, t = rows(a, np.array([b]))
        d, q = np.arange(len(u)) % 336 // 48, np.empty((len(u), len(P)), "f")
        for k in range(7):
            m = d == k
            q[m] = kde_quantiles(a, u[m], j[m], t[m], self.settings[k])
        return q.reshape(1, len(a["scale"]), 336, len(P))


# ---------------------------------------------------------------- test
def test(arm, part="0/1", published=False, size=None):
    """With `size`, the model has this size in place of the chosen one (folder ARM_SIZE); a check, not part of the plan."""
    visit = arm in ("visit", "visits")
    a = data(visit)
    n, thr = len(a["scale"]), limit(a)
    model = (
        Density(a)
        if arm == "kde"
        else Fit(a, arm, deadline=None)
        if published
        else Trees(a, arm, (size, *best(arm)[1:]) if size else None)
    )
    k, m = map(int, part.split("/"))
    folder = OUT / ("published" if published else "test") / (f"{arm}_{size}" if size else arm)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    tic = time.time()
    lo, mid, hi = (int(np.searchsorted(P, v)) for v in (0.1, 0.5, 0.9))
    for b in a["anchors"][k::m]:
        f = folder / f"{b}.npz"
        if f.exists():
            continue
        q = np.asarray(model.forecast(int(b), [0]))[0][:, :336]
        assert (np.diff(q, axis=-1) >= 0).all() and np.isfinite(q).all()
        u, j, t = rows(a, np.array([b]))
        inside = np.arange(b, b + 336) < a["split"][-1]
        y = np.where(np.tile(inside, n), truth(a, u, j, t), np.nan)
        s = crps_of(q.reshape(-1, len(P)), P, y, thr[j].astype(float))
        y = y.reshape(n, 336)
        tmp = f.with_suffix(".part.npz")
        np.savez(tmp, crps=s[:, 0].reshape(n, 336).astype("f"), tail=s[:, 1].reshape(n, 336).astype("f"), error=np.abs(q[..., mid] - y).astype("f"),
                 inside=np.where(np.isfinite(y), (q[..., lo] <= y) & (y <= q[..., hi]), np.nan).astype("f"), width=np.where(np.isfinite(y), q[..., hi] - q[..., lo], np.nan).astype("f"))  # fmt: skip
        tmp.replace(f)
    print("test", folder.name, part, round(time.time() - tic), "s", flush=True)


# ---------------------------------------------------------------- report
B = 3999
MEASURES = ["crps", "tail", "error", "inside", "width"]
PAIRS = [
    ("uni", "calendar"),
    ("calendar", "control"),
    ("control", "solar"),
    ("control", "air"),
    ("control", "pollen"),
    ("control", "beds"),
    ("control", "joint"),
    ("visit", "visits"),
    ("uni", "calendar_large"),
    ("calendar_large", "control"),
]


def sums(folder, anchors, start):
    """Counts and sums for each fortnight of issues, site and day after issue (index 7: week). Readings before the test start do not count."""
    block = (anchors - anchors[0]) // (48 * 14)
    x = np.zeros(
        (1 + block.max(), len(np.load(folder / f"{anchors[0]}.npz")["crps"]), 8, 1 + len(MEASURES))
    )
    for b, g in zip(anchors, block, strict=True):
        with np.load(folder / f"{b}.npz") as z:
            v = np.stack([z[m] for m in MEASURES], -1).astype(float)
        v[:, np.arange(b, b + 336) < start] = np.nan
        ok = np.isfinite(v[..., 0])
        assert (np.isfinite(v[..., 3]) == ok).all()
        c = np.concatenate([ok[..., None], np.nan_to_num(v)], -1).reshape(len(v), 7, 48, -1).sum(2)
        x[g, :, :7] += c
        x[g, :, 7] += c.sum(1)
    return x


def portfolio(x, w=None):
    """Mean over sites of the site means in per cent; with weights w one value for each draw."""
    t = x.sum(0) if w is None else np.einsum("bg,gsdm->bsdm", w, x)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * np.nanmean(t[..., 1:] / t[..., :1], axis=-3), 100 * t[..., 1:] / t[..., :1]


def report(published=False):
    import pandas as pd
    from grid import load

    root = OUT / ("published" if published else "test")
    x, total, draws, sites, out = {}, {}, {}, {}, []
    for f in sorted(p.name for p in root.iterdir() if p.is_dir()):
        visit = f in ("visit", "visits")
        a = load("visit" if visit else "main")
        anchors = a["anchors"]
        if len(list((root / f).glob("[0-9]*[0-9].npz"))) < len(anchors):
            print("not complete:", f)
            continue
        x[f] = sums(root / f, anchors, a["split"][4])
        assert x[f][:, :, 7, 0].sum() == (
            582_157 if visit else 9_584_082
        )  # as in the published test
        w = np.random.default_rng(20261221).exponential(size=(B, len(x[f])))
        total[f], sites[f] = portfolio(x[f])
        draws[f] = np.concatenate([portfolio(x[f], k)[0] for k in np.array_split(w, 40)])
        lo, hi = np.quantile(draws[f], [0.025, 0.975], axis=0)
        for d in range(8):
            row = dict(
                arm=f,
                reference="",
                lead="week" if d == 7 else f"day_{d + 1}",
                readings=int(x[f][:, :, d, 0].sum()),
            )
            for i, m in enumerate(MEASURES):
                row.update({m: total[f][d, i], f"{m}_lo": lo[d, i], f"{m}_hi": hi[d, i]})
            out.append(row)
    for a, b in PAIRS:
        if a in x and b in x:
            assert (x[a][..., 0] == x[b][..., 0]).all()
            lo, hi = np.quantile(draws[b] - draws[a], [0.025, 0.975], axis=0)
            for d in range(8):
                row = dict(
                    arm=b,
                    reference=a,
                    lead="week" if d == 7 else f"day_{d + 1}",
                    improved=int((sites[b][:, d, 0] < sites[a][:, d, 0]).sum()),
                    sites=len(sites[a]),
                )
                for i, m in enumerate(MEASURES):
                    row.update(
                        {
                            m: total[b][d, i] - total[a][d, i],
                            f"{m}_lo": lo[d, i],
                            f"{m}_hi": hi[d, i],
                        }
                    )
                out.append(row)
    t = pd.DataFrame(out)
    for k in ("readings", "improved", "sites"):
        t[k] = t[k].astype("Int64")  # whole numbers in the file
    folder = HOME / "private/baselines"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    t.to_csv(
        folder / ("published.csv" if published else "test.csv"), index=False, float_format="%.6g"
    )
    np.savez(folder / ("published_sites.npz" if published else "test_sites.npz"), **sites)
    print(
        t[t.lead.isin(["day_1", "day_7", "week"])].drop(columns=["readings"]).round(3).to_string()
    )


if __name__ == "__main__":
    os.umask(0o077)
    what, rest = sys.argv[1], sys.argv[2:]
    part = rest[rest.index("--part") + 1] if "--part" in rest else "0/1"
    if what == "check":
        test(rest[0], part, published=True)
    elif what == "test":
        test(rest[0], part, size=rest[rest.index("--size") + 1] if "--size" in rest else None)
    elif what == "choose_kde":
        choose_kde()
    elif what == "report":
        report("published" in rest)
    else:
        globals()[what](rest[0])
