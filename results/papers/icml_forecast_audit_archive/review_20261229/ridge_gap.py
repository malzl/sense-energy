"""Check of a claimed three-term formula for the training mix without bias in ridge regression (review of 29 December).

Every date is trained at 16:30 with weight w and at midnight with weight 1 - w. For lead subsets (whole day, first six
hours, the other 18) the script gives, per weight: the difference in optimism measured by cross-fitting, R(s) - R(t), and
the first-order prediction from held-out errors e and leverages h,

    2 w h_ss e_s^2 - 2 (1 - w) h_tt e_t^2 + 2 (1 - 2w) h_st e_s e_t        (mean over dates, summed over leads),

then the roots of both in w, and the closed form w* = (h_tt L_t - h_st C) / (h_ss L_s + h_tt L_t - 2 h_st C) at w = 1/2.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/scripts/icml_comparison/practice"))
from ridge import ORIGINS, folds, inputs, rows  # noqa: E402
from ridge_terms import EARLY, LATE, fit  # noqa: E402

GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
SETS = {"whole_day": slice(0, 48), "first_6h": slice(0, 12), "other_18h": slice(12, 48)}


def crossing(w, b):
    k = np.flatnonzero(np.sign(b[:-1]) != np.sign(b[1:]))
    if len(k) != 1:
        return np.nan
    (k,) = k
    return w[k] - b[k] * (w[k + 1] - w[k]) / (b[k + 1] - b[k])


def main(src, lam=1.0):
    x, _, day = rows(src)
    parts = [inputs(x, known, False, day % 7) for known in ORIGINS]
    a, y = np.stack([q[0] for q in parts]), parts[0][1]
    n, out = len(y), []
    for w in GRID:
        v = np.zeros((len(ORIGINS), n))
        v[EARLY], v[LATE] = w, 1 - w
        acc = {k: np.zeros(8) for k in SETS}  # in_s, in_t, out_s, out_t, pred, L_s, L_t, C
        lev = np.zeros(3)
        for rep in range(4):
            f = folds(n, rep)
            ins, es, et = np.zeros((2, n, 48)), np.zeros((n, 48)), np.zeros((n, 48))
            h = np.zeros((3, n))
            for k in range(5):
                tr = f != k
                g, _, b = fit(a[:, tr], v[:, tr], y[tr], lam)
                for j, t in enumerate((EARLY, LATE)):
                    e = y - a[t] @ b
                    ins[j, tr] += e[tr] ** 2 / 4
                    (es if j == 0 else et)[~tr] = e[~tr]
                xs, xt = a[EARLY][~tr], a[LATE][~tr]
                h[0, ~tr] = np.einsum("ij,ij->i", xs @ g, xs)
                h[1, ~tr] = np.einsum("ij,ij->i", xt @ g, xt)
                h[2, ~tr] = np.einsum("ij,ij->i", xs @ g, xt)
            lev += h.mean(1) / 4
            for name, sl in SETS.items():
                ss, tt, st = (es[:, sl] ** 2).mean(1), (et[:, sl] ** 2).mean(1), (es[:, sl] * et[:, sl]).mean(1)
                pred = (2 * w * h[0] * ss - 2 * (1 - w) * h[1] * tt + 2 * (1 - 2 * w) * h[2] * st).mean()
                acc[name] += np.array([ins[0][:, sl].mean(), ins[1][:, sl].mean(), ss.mean(), tt.mean(), pred, ss.mean(), tt.mean(), st.mean()]) / 4
        for name, q in acc.items():
            out.append(dict(src=src, leads=name, w=w, measured=(q[2] - q[0]) - (q[3] - q[1]), predicted=q[4], L_s=q[5], L_t=q[6], C=q[7],
                            h_ss=lev[0], h_tt=lev[1], h_st=lev[2], bias_pct=100 * ((q[2] - q[0]) - (q[3] - q[1])) / q[2], gain_pct=100 * (1 - q[3] / q[2])))
    return pd.DataFrame(out)


if __name__ == "__main__":
    d = pd.concat([main(s) for s in ("sense", "uci")], ignore_index=True)
    d.to_csv(Path(__file__).with_name("ridge_gap.csv"), index=False, float_format="%.8g")
    res = []
    for (src, leads), q in d.groupby(["src", "leads"], sort=False):
        half = q[q.w == 0.5].iloc[0]
        closed = (half.h_tt * half.L_t - half.h_st * half.C) / (half.h_ss * half.L_s + half.h_tt * half.L_t - 2 * half.h_st * half.C)
        rho = half.h_st / np.sqrt(half.h_ss * half.h_tt)
        nested = 1 / (2 + (half.L_s - half.L_t) / (half.L_t * (1 - rho)))
        res.append(dict(src=src, leads=leads, gain_at_half=half.gain_pct, bias_at_half=half.bias_pct, root_measured=crossing(GRID, q.measured.to_numpy()),
                        root_predicted=crossing(GRID, q.predicted.to_numpy()), closed_form=closed, nested_form=nested, L_s=half.L_s, L_t=half.L_t, C=half.C, rho=rho))
    pd.set_option("display.width", 220)
    print(pd.DataFrame(res).round(4).to_string(index=False))
