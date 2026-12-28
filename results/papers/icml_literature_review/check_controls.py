"""Audit of the pilot on archived data. Run with the project Python from the repository root.
No model inference. The inputs stay on disk. Tables are printed to stdout only.
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code/scripts/icml_scout")
from tomo_lib import OUT, V2, margin_draws, quantile_crps, sample_crps

N = 64
root = OUT / "cache" / "base_c8192_test"
c = pd.read_parquet(root / "cases.parquet")
roster = pd.read_csv(V2 / "roster.csv").set_index("j")
m = pd.read_csv(root / "masks.csv")
mask = np.load(root / "masks.npy")
k = np.flatnonzero(m["size"] == 48).item()
levels, al = [np.load(root / (key + ".npy")) for key in ("levels", "agg_levels")]
with np.load(V2 / "panel.npz") as data:
    y = data["y"][c["first"].to_numpy()[:, None] + np.arange(48), c.j.to_numpy()[:, None]]
sc = c.j.map(roster.scale_kwh).to_numpy()
assert (c["first"] - c["last"] == 16).all()
q0 = []
a0 = []
viol = []
for p in sorted(root.glob("part_*.npz")):
    with np.load(p) as data:
        q = data["q"]
        a = data["agg"]
    q0.append(q)
    a0.append(a[:, k].copy())
    # Necessary inequalities within the nested 2- and 4-step windows, plus
    # a direct compatibility check with fixed marginal quantiles.
    b = np.flatnonzero((m["size"] == 4) & (m.kind == "window"))
    assert np.array_equal(mask[b], mask[np.arange(45)] | mask[2 + np.arange(45)])
    hi = a[:, b, 1]
    tol = np.maximum(1e-5, 0.001 * np.abs(hi))
    viol.append(
        np.stack(
            [
                np.maximum(a[:, :45, 1], a[:, 2:47, 1]) > hi + tol,
                np.minimum(a[:, :45, 2], a[:, 2:47, 2]) + tol < a[:, b, 2],
            ],
            axis=-1,
        )
    )
    del a
q = np.concatenate(q0)
agg = np.concatenate(a0)
del q0, a0
assert len(q) == len(c)
complete = np.isfinite(y).all(1)
orig = pd.read_parquet(OUT / "scores_variants_base_c8192_test_full.parquet")
decision = pd.read_parquet(OUT / "decision_base_c8192_test.parquet")
rec = orig[orig.method == "recon"].set_index("case").sort_index()
print(
    "nested violations max/min, tolerance .001 x 4-step max",
    np.concatenate(viol)[complete].mean((0, 1, 2)),
)
print("cases", complete.sum(), len(rec))
t = rec.index.to_numpy()
j = c.j.to_numpy()
first = c["first"].to_numpy()
last = c["last"].to_numpy()
don = {}
affected = 0
bad = 0
old = {}
for s in np.unique(j):
    u = np.flatnonzero((j == s) & complete)
    u = u[np.argsort(first[u])]
    for pos, i in enumerate(u):
        if pos < 64:
            continue
        old[i] = u[:pos]
        eligible = u[first[u] + 47 <= last[i]]
        if len(eligible) < pos:
            affected += 1
        if len(eligible) < 64:
            bad += 1
            continue
        don[i] = eligible
assert set(old) == set(t)
ix = np.array(sorted(don))
dix = np.intersect1d(ix, decision["case"].unique())
print("history unavailable", affected, "lost", bad, "eligible", len(ix), len(dix), flush=True)
rng = np.random.default_rng(108)
# Re-evaluate the six spread choices using only fully observed days.
scales = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.1])
sby = np.zeros((len(c), len(scales)))
pit = np.zeros(q.shape[:2], dtype=np.float32)
for lo in range(0, len(q), 384):
    sel = np.arange(lo, min(lo + 384, len(q)))
    sel = sel[complete[sel]]
    if not len(sel):
        continue
    for i in sel:
        for h in range(48):
            pit[i, h] = np.interp(y[i, h], q[i, h], levels)
    med = q[sel, :, 51:52]
    for col, s in enumerate(scales):
        pred = np.maximum(med + s * (q[sel] - med), 0)
        sby[sel, col] = quantile_crps(pred, y[sel], levels).mean(1)


def ranks(x):
    return x.argsort(axis=1).argsort(axis=1)


def reorder(x, shape):
    return np.take_along_axis(x, ranks(shape), axis=1)


def shape(x):
    s = np.sort(x, axis=-1)[..., ::-1]
    return np.maximum.reduce(
        [
            s[..., 0] - 0.2,
            ((s.cumsum(-1) - 0.8) / np.arange(1, 49)).max(-1),
            np.zeros_like(s[..., 0]),
        ]
    )


def measures(x):
    hi = x.max(-1)
    return dict(
        peak=hi,
        ramp=np.abs(np.diff(x, axis=-1)).max(-1),
        shaved=shape(x),
        broad=(x >= 0.9 * hi[..., None]).sum(-1),
        tpeak=x.argmax(-1),
        step_crps=x.swapaxes(1, 2),
        **{"range": hi - x.min(-1)},
    )


def run(x, ceil):
    left = 0.8
    peak = -1e9
    for h in range(48):
        load = x[..., h]
        flow = np.minimum(left, np.clip(load - ceil, 0, 0.2))
        left = left - flow
        peak = np.maximum(peak, load - flow)
    return peak


def choose(x):
    lo = np.maximum(x.max(-1).min(-1) - 0.2, 0)
    hi = x.max((1, 2))
    grid = np.linspace(lo, hi, 64, axis=-1)
    m = run(x[:, :, None, :], grid[:, None, :]).mean(1)
    return grid[np.arange(len(x)), m.argmin(1)]


def fix_ends(x, ah, al):
    # Rank-match a path to the predicted daily endpoints. Clip at zero
    # and keep the original relative position of each value within its path.
    ma = x.max(-1)
    mi = x.min(-1)
    hi = reorder(ah, ma)
    low = np.minimum(hi, reorder(al, mi))
    rel = np.divide(x - mi[..., None], np.maximum(1e-9, (ma - mi)[..., None]))
    return low[..., None] + rel * (hi - low)[..., None]


scores = []
gains = []
for lo in range(0, len(ix), 128):
    ids = ix[lo : lo + 128]
    obs = y[ids] / sc[ids, None]
    sy = measures(obs[:, None, :])
    z = margin_draws(q[ids], levels, N) / sc[ids, None, None]
    a = margin_draws(agg[ids], al, N) / sc[ids, None, None]
    donor = np.stack([don[i][-64:] for i in ids])
    assert (first[donor] + 47 <= last[ids, None]).all()
    hist = pit[donor] + 1e-6 * rng.random(donor.shape + (48,))
    fh = np.array([scales[np.argmin(sby[don[i]].mean(0))] for i in ids])
    med = z[:, 31:32, :]
    ar = rng.normal(size=z.shape)
    for h in range(1, 48):
        ar[:, :, h] = 0.9 * ar[:, :, h - 1] + np.sqrt(0.19) * ar[:, :, h]
    base = reorder(z, ar)
    paths = {
        "prior64": reorder(z, hist),
        "recal64": reorder(np.maximum(0, med + fh[:, None, None] * (z - med)), hist),
        "ar90": base,
        "ar90_peak": np.maximum(
            0, base + (reorder(a[:, :, 1], base.max(-1)) - base.max(-1))[..., None]
        ),
        "ar90_ends": fix_ends(base, a[:, :, 1], a[:, :, 2]),
    }
    dec = np.isin(ids, dix)
    for name, x in paths.items():
        row = {"case": ids, "method": name}
        for key, v in measures(x).items():
            f = sample_crps(v, sy[key][..., 0])
            row[key] = f.mean(-1) if f.ndim == 2 else f
        scores.append(pd.DataFrame(row))
        ceiling = choose(x[dec])
        gains.append(
            pd.DataFrame(
                dict(
                    case=ids[dec], method=name, reduction=obs[dec].max(-1) - run(obs[dec], ceiling)
                )
            )
        )
    # One direct forecast only. A 2 h battery cannot reduce a peak by more
    # than its power rating. Also test a plug-in based on the median profile.
    pred = a[:, :, 1]
    h = q[ids, :, 51] / sc[ids, None]
    for name, d in [("max_minus_cap", 0.2), ("max_minus_median", (h.max(-1) - shape(h))[:, None])]:
        scores.append(
            pd.DataFrame(
                dict(
                    case=ids,
                    method=name,
                    shaved=sample_crps(np.maximum(0, pred - d), sy["shaved"][:, 0]),
                )
            )
        )
    if lo % 4096 == 0:
        print("checked", lo, flush=True)
metrics = ["peak", "ramp", "shaved", "range", "broad", "tpeak", "step_crps"]
r = pd.concat([orig[["case", "method"] + metrics], *scores])
r = r[r.case.isin(ix)]
r["site"] = j[r.case]
print("Equal site CRPS*100")
print(
    (100 * r.groupby(["method", "site"])[metrics].mean().groupby("method").mean())
    .round(4)
    .to_string()
)
dd = pd.concat([decision.loc[decision.case.isin(dix), ["case", "method", "reduction"]], *gains])
dd = dd.pivot(index="case", columns="method", values="reduction").loc[dix]
perf = decision[decision.method == "oracle"].set_index("case").perfect.loc[dix].to_numpy()


def weights(ix):
    f = c.loc[ix]
    cl = pd.factorize(f.j.map(roster.trust))[0]
    day = ((f.day - f.day.min()).dt.days // 14).to_numpy()
    r = np.random.default_rng(2718)
    return (
        r.exponential(size=(3999, cl.max() + 1))[:, cl]
        * r.exponential(size=(3999, day.max() + 1))[:, day]
    )


W = weights(dix)
print("Capture and paired recon minus alternative in points, trust and fortnight multipliers")
for m in dd:
    b = 100 * (W @ (dd.recon - dd[m]).to_numpy()) / (W @ perf)
    print(
        m,
        round(100 * dd[m].sum() / perf.sum(), 3),
        round(100 * (dd.recon - dd[m]).sum() / perf.sum(), 3),
        np.round(np.percentile(b, [2.5, 97.5]), 3),
    )
print("Selected paired % changes in CRPS relative to comparator")
methods = [
    "recon",
    "prior64",
    "recal64",
    "ar90",
    "ar90_peak",
    "ar90_ends",
    "max_minus_cap",
    "max_minus_median",
]
vals = r.set_index(["method", "case"])[metrics]
v = np.stack([vals.loc[z].loc[ix].to_numpy() for z in methods], axis=1)
f = c.loc[ix]
days = ((f.day - f.day.min()).dt.days // 14).to_numpy()
gen = np.random.default_rng(2718)
wd = gen.exponential(size=(3999, days.max() + 1))
wt = gen.exponential(size=(3999, roster.trust.nunique()))
X = np.zeros((4000, v.shape[1], v.shape[2]))
for site in np.unique(j[ix]):
    ii = np.flatnonzero(j[ix] == site)
    dw = wd[:, days[ii]]
    ww = (
        dw
        / dw.sum(1, keepdims=True)
        * wt[:, pd.factorize(roster.trust)[0][roster.index.get_loc(site)], None]
    )
    X[0] += v[ii].mean(0)
    X[1:] += (ww @ v[ii].reshape(len(ii), -1)).reshape(3999, *X.shape[1:])
for k, meth in enumerate(methods[1:], 1):
    g = 100 * (X[:, 0] / X[:, k] - 1)
    print(
        meth,
        " ".join(
            "%s %.2f [%.2f,%.2f]" % (name, g[0, a], *np.percentile(g[1:, a], [2.5, 97.5]))
            for a, name in enumerate(metrics)
            if np.isfinite(g[0, a])
        ),
    )
