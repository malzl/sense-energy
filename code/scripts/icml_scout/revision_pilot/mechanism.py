# ruff: noqa: UP031
"""Does the over-reaction to the issued temperature sit where the control run departs from the ensemble mean?
All inputs known at issue. No model is run. e = median - truth; D = e_flag - e_temp = m_flag - m_temp."""

import sys

import numpy as np
from load import ANCHORS, OFF, ROOT, get

HALF = 1_800_000_000_000
m = np.load(ROOT / "main.npz")
w = np.load(ROOT / "main_weather.npz")  # noqa: E702
utc, wall = m["utc"], m["wall"]
N = len(utc)
CHP = m["chp"].astype(bool)  # noqa: E702
slotutc = (utc - wall[0]) // HALF
runs_all = (slotutc - 16) // 48


def values(z, ids, runs):
    ii = np.minimum(ids, N - 1)
    step = slotutc[ii] + (ids - ii) - 48 * runs
    left, r = step // 12, (step + 11) // 12
    rr = np.maximum(0, runs)
    ok = (runs >= 0) & (r < z.shape[2]) & (rr < z.shape[0])
    rr = np.minimum(rr, z.shape[0] - 1)
    r2 = np.minimum(r, z.shape[2] - 1)
    l2 = np.minimum(left, z.shape[2] - 1)  # noqa: E702
    x = z[rr, :, r2]
    c = z[rr, :, l2]  # noqa: E702
    x = c + (x - c) * (step % 12)[:, None] / 12
    return np.where(ok[:, None], x, np.nan)


ctrl, mean = w["temp"].astype("f8"), w["temp_mean"].astype("f8")
past = values(ctrl, np.arange(N), runs_all)  # the series the model sees in its context
key_c, key_f = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("flag", "temperature")
Ec, Ef = np.asarray(get(key_c)), np.asarray(get(key_f))
nd = len(ANCHORS)
NB = 14
BLK = np.arange(nd) // NB
B = BLK.max() + 1  # noqa: E702
rng = np.random.default_rng(1)
DR = rng.integers(0, B, (999, B))  # noqa: E702
lead = np.arange(336)
day = lead // 48  # noqa: E702
# strata of disagreement between control and ensemble mean, in degrees C
EDGES = [0, 0.5, 1.0, 2.0, 99]
S = np.zeros((B, 2, 7, len(EDGES) - 1, 3))  # block, site group, day, stratum, (eD, DD, n)
G = np.zeros(
    (B, 2, 7, 6)
)  # block, group, day, (n, se_flag, se_temp, se_shrunk, se_mean_ratio, se_half)
for i, b in enumerate(ANCHORS):
    for j, d in enumerate(OFF):
        u = b + d
        ids = u + lead  # noqa: E702
        c = values(ctrl, ids, np.full(336, runs_all[u]))
        mu = values(mean, ids, np.full(336, runs_all[u]))  # noqa: E702
        # recent level known at issue: same half-hour on the 7 latest days that end before the issue
        back = (lead // 48 + 1) * 48
        ref = np.mean([past[np.clip(ids - back - 48 * k, 0, N - 1)] for k in range(7)], 0)
        ec, ef = Ec[i, j].T.astype("f8"), Ef[i, j].T.astype("f8")  # [lead, site]
        D = ec - ef
        ok = np.isfinite(D) & np.isfinite(c) & np.isfinite(mu) & np.isfinite(ref)
        gap = np.abs(c - mu)
        ca, ma = c - ref, mu - ref
        ratio = np.clip(
            np.where(np.abs(ca) > 1e-6, ma / np.where(np.abs(ca) > 1e-6, ca, 1), 1.0), 0.0, 1.0
        )
        e_ratio = ec - ratio * D  # m_flag + ratio*(m_temp - m_flag)
        for g, sm in enumerate((np.ones(77, bool), ~CHP)):
            okg = ok & sm[None, :]
            for dd in range(7):
                sl = okg & (day == dd)[:, None]
                for s in range(len(EDGES) - 1):
                    q = sl & (gap >= EDGES[s]) & (gap < EDGES[s + 1])
                    S[BLK[i], g, dd, s] += [(ec[q] * D[q]).sum(), (D[q] ** 2).sum(), q.sum()]
                G[BLK[i], g, dd] += [
                    sl.sum(),
                    (ec[sl] ** 2).sum(),
                    (ef[sl] ** 2).sum(),
                    0.0,
                    (e_ratio[sl] ** 2).sum(),
                    ((ec[sl] - 0.5 * D[sl]) ** 2).sum(),
                ]
for g, name in enumerate(("all 77 sites", "without CHP")):
    print(
        f"\n## {key_c} -> {key_f}, {name}: lam* by lead day and by |control - ensemble mean| at the target time"
    )
    print(
        "   day   "
        + "   ".join(
            f"{EDGES[s]:.1f}-{EDGES[s + 1]:.1f} C [95% CI] (share)" for s in range(len(EDGES) - 1)
        )
    )
    for dd in range(7):
        cells = []
        for s in range(len(EDGES) - 1):
            T = S[:, g, dd, s]
            tot = T.sum(0)
            bt = T[DR].sum(1)  # noqa: E702
            lo, hi = np.percentile(bt[:, 0] / bt[:, 1], [2.5, 97.5])
            cells.append(
                "%5.2f [%5.2f,%5.2f] (%2.0f%%)"
                % (tot[0] / tot[1], lo, hi, 100 * tot[2] / S[:, g, dd, :, 2].sum())
            )  # noqa: UP031
        print(f"   d{dd + 1}   " + "   ".join(cells))
    print(
        "   MSE gain over the no-temperature forecast, per cent [95% CI]: as issued | adjustment scaled by (mean anomaly / control anomaly), clipped to 0..1"
    )
    for dd in range(7):
        T = G[:, g, dd]
        tot = T.sum(0)
        bt = T[DR].sum(1)  # noqa: E702
        f = lambda X, k: 100 * (X[..., 1] - X[..., k]) / X[..., 1]  # noqa: E731
        a = f(tot, 2)
        r = f(tot, 4)  # noqa: E702
        la, ha = np.percentile(f(bt, 2), [2.5, 97.5])
        lr, hr = np.percentile(f(bt, 4), [2.5, 97.5])  # noqa: E702
        dl, dh = np.percentile(f(bt, 4) - f(bt, 2), [2.5, 97.5])
        print(
            "   d%d   %5.2f [%5.2f,%5.2f] | %5.2f [%5.2f,%5.2f] | difference %5.2f [%5.2f,%5.2f]"
            % (dd + 1, a, la, ha, r, lr, hr, r - a, dl, dh)
        )  # noqa: UP031
