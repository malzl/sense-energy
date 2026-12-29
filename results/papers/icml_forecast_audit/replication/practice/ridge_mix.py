"""Removal version of the training mix without bias, by lead subset (PROTOCOL.md, study S).

Every date is trained at 16:30 (s) with weight w and at midnight (t) with weight 1 - w. For a date in the fit, let r(u)
be its in-sample residuals, h_uv = x(u)' G x(v) its leverages in that fit and M = [[w h_ss, (1-w) h_st], [w h_st, (1-w) h_tt]].
The errors of the fit without the date are e = (I - M)^-1 r, exactly, so r(u) = e(u) - d(u) with d = M e and the optimism
of the squared error is e(u)^2 - r(u)^2 = 2 e(u) d(u) - d(u)^2. To first order in the leverages,

    O(s) - O(t) = 2 w h_ss e_s^2 - 2 (1 - w) h_tt e_t^2 + 2 (1 - 2w) h_st e_s e_t,

which at w = 1/2 is h_ss e_s^2 - h_tt e_t^2. The script follows three differences in optimism over a grid of w: measured by
five-fold cross-fitting as in the paper, by removing single dates (exact), and the first-order expression, each for the
whole day, the first six hours and the other 18 hours of the target day.

    python ridge_mix.py [penalty ...]      # default 1.0; writes tables/ridge_mix.csv and tables/ridge_mix_roots.csv
"""

import sys

import numpy as np
import pandas as pd
from ridge import ORIGINS, OUT, folds, inputs, rows
from ridge_terms import EARLY, LATE, fit

GRID = np.array([0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0])
SETS = {"whole day": slice(0, 48), "first six hours": slice(0, 12), "other 18 hours": slice(12, 48)}


def crossing(w, b):
    """The root of a curve that changes sign once, by linear interpolation between grid points."""
    k = np.flatnonzero(np.sign(b[:-1]) != np.sign(b[1:]))
    if len(k) != 1:
        return np.nan
    (k,) = k
    return w[k] - b[k] * (w[k + 1] - w[k]) / (b[k + 1] - b[k])


def removed(r_s, r_t, h_ss, h_tt, h_st, w):
    """Errors of the fit without each date, from its in-sample residuals (dates x leads) and leverages (dates)."""
    a, b, c, d = 1 - w * h_ss, (1 - w) * h_st, w * h_st, 1 - (1 - w) * h_tt
    det = (a * d - b * c)[:, None]
    return (d[:, None] * r_s + b[:, None] * r_t) / det, (c[:, None] * r_s + a[:, None] * r_t) / det


def main(src, lam):
    x, _, day = rows(src)
    parts = [inputs(x, known, False, day % 7) for known in ORIGINS]
    a, y = np.stack([q[0] for q in parts]), parts[0][1]
    n, out = len(y), []
    for w in GRID:
        v = np.zeros((len(ORIGINS), n))
        v[EARLY], v[LATE] = w, 1 - w
        acc = {k: np.zeros(9) for k in SETS}  # in s, in t, out s, out t, removal, first order, L_s, L_t, C
        lev = np.zeros(3)
        for rep in range(4):
            f = folds(n, rep)
            ins, held = np.zeros((2, n, 48)), np.zeros((2, n, 48))
            loo, first, mom = np.zeros((n, 48)), np.zeros((n, 48)), np.zeros((3, n, 48))
            for k in range(5):
                tr = f != k
                g, _, b = fit(a[:, tr], v[:, tr], y[tr], lam)
                res = [y - a[t] @ b for t in (EARLY, LATE)]
                for j in range(2):
                    ins[j, tr] += res[j][tr] ** 2 / 4
                    held[j, ~tr] = res[j][~tr] ** 2
                xs, xt = a[EARLY][tr], a[LATE][tr]
                h_ss, h_tt, h_st = (np.einsum("ij,ij->i", p @ g, q) for p, q in ((xs, xs), (xt, xt), (xs, xt)))
                e_s, e_t = removed(res[0][tr], res[1][tr], h_ss, h_tt, h_st, w)
                loo[tr] += ((e_s**2 - res[0][tr] ** 2) - (e_t**2 - res[1][tr] ** 2)) / 4
                first[tr] += (2 * w * h_ss[:, None] * e_s**2 - 2 * (1 - w) * h_tt[:, None] * e_t**2 + 2 * (1 - 2 * w) * h_st[:, None] * e_s * e_t) / 4
                for j, m in enumerate((e_s**2, e_t**2, e_s * e_t)):
                    mom[j, tr] += m / 4
                lev += np.array([h_ss.mean(), h_tt.mean(), h_st.mean()]) / 20
            for name, sl in SETS.items():
                q = [ins[0][:, sl], ins[1][:, sl], held[0][:, sl], held[1][:, sl], loo[:, sl], first[:, sl], mom[0][:, sl], mom[1][:, sl], mom[2][:, sl]]
                acc[name] += np.array([z.mean() for z in q]) / 4
        for name, q in acc.items():
            measured = (q[2] - q[0]) - (q[3] - q[1])
            out.append(dict(src=src, lam=lam, leads=name, w=w, measured=measured, removal=q[4], first_order=q[5], L_s=q[6], L_t=q[7], C=q[8],
                            h_ss=lev[0], h_tt=lev[1], h_st=lev[2], bias_pct=100 * measured / q[2], gain_pct=100 * (1 - q[3] / q[2])))
    return pd.DataFrame(out)


def roots(d):
    res = []
    for (src, lam, leads), q in d.groupby(["src", "lam", "leads"], sort=False):
        half = q[q.w == 0.5].iloc[0]
        res.append(dict(src=src, lam=lam, leads=leads, gain_at_half=half.gain_pct, bias_at_half=half.bias_pct, left_at_half=half.first_order,
                        root_measured=crossing(GRID, q.measured.to_numpy()), root_removal=crossing(GRID, q.removal.to_numpy()),
                        root_first_order=crossing(GRID, q.first_order.to_numpy()), L_s=half.L_s, L_t=half.L_t, C=half.C, h_ss=half.h_ss, h_tt=half.h_tt, h_st=half.h_st))
    return pd.DataFrame(res)


if __name__ == "__main__":
    lams = [float(v) for v in sys.argv[1:]] or [1.0]
    name = "ridge_mix" if lams == [1.0] else "ridge_mix_penalties"
    d = pd.concat([main(s, lam) for lam in lams for s in ("sense", "uci")], ignore_index=True)
    d.to_csv(OUT / f"{name}.csv", index=False, float_format="%.8g")
    r = roots(d)
    r.to_csv(OUT / f"{name}_roots.csv", index=False, float_format="%.8g")
    pd.set_option("display.width", 220)
    print(r.round(4).to_string(index=False))
