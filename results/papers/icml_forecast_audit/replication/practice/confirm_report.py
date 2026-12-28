"""Outcomes C1 to C6 of CONFIRM.md, with all 3,999 paired draws. Writes aggregates only.

    python confirm_report.py
"""

import confirm as C
import design as D
import numpy as np
import pandas as pd
from report import TABLES, band, cut, draws

S = len(C.STAGES) + 1  # pretrained weights first
E, M = C.GRID.index(C.EARLY), C.GRID.index(C.LATE)
SAME = (1, 2, 5, 6)  # zones 2, 3 and 7 of GFC12 carry one series up to scale, and zone 6 follows it closely


def load(src, arm, day):
    """Per repetition: in-sample and held-out losses for every stage at both origins, then on the grid."""
    parts, future = [], []
    for rep in range(C.REPS):
        inn = out = a = b = 0
        for fold in range(D.FOLDS):
            with np.load(C.OUT / f"{src}-{arm}-{rep}-{fold}.npz") as f:
                z = np.concatenate([f["cr"].transpose(1, 0, 2).reshape(len(day), -1), f["grid"]], 1).astype(float)
                tr, te = f["train"], f["test"]
                future.append(f["future"].astype(float))
            assert not (tr & te).any()
            inn, out, a, b = inn + z * tr[:, None], out + z * te[:, None], a + tr.astype(int), b + te
        assert (a >= 3).all() and (b == 1).all()
        parts.append(np.concatenate([inn / a[:, None], out], 1))
    return parts, np.mean(np.reshape(future, (C.REPS, D.FOLDS, -1, 2)), 1)


def backtest(z):
    """In-sample and held-out benefit of the update and their gap. Optimism at the early origin also as a share of the
    held-out loss there, and the share of it that is left at the late origin."""
    t, h = cut(z[:, 0], z[:, 1]), cut(z[:, 2], z[:, 3])
    a, b = z[:, 2] - z[:, 0], z[:, 3] - z[:, 1]
    kept = np.divide(100 * b, a, out=np.full(len(z), np.nan), where=a != 0)  # undefined for the pretrained weights
    return dict(train=t, held=h, gap=h - t, R_early=a, R_late=b, share_early=100 * a / z[:, 2], kept_late=kept)


def kink(z):
    """Second differences at the inner hourly origins 16:00 to 23:00, as % of the loss at 16:00."""
    q = z[:, :10]  # 15:00 to midnight
    return 100 * ((q[:, :-2] + q[:, 2:]) / 2 - q[:, 1:-1]) / z[:, [E]]


def main():
    rows = []
    for src in C.FOLDER:
        sets = C.data(src)
        _, _, series, day = sets["train"]
        _, _, later_series, later_day = sets["later"]
        gap = {}
        for arm in C.ARMS:
            parts, future = load(src, arm, day)
            z = draws([(p, series, day) for p in parts])
            inn, out = np.split(z, 2, axis=1)
            for k in range(S):
                v = backtest(np.c_[inn[:, 2 * k : 2 * k + 2], out[:, 2 * k : 2 * k + 2]])
                gap[arm, k] = v["gap"]
                for name, x in v.items():
                    rows.append([src, arm, (0, *C.STAGES)[k], name, *band(x)])
            if src == "gfc12":  # sensitivity: the four similar zones share their weight in every draw
                one = np.where(np.isin(series, SAME), SAME[0], series)
                a, b = np.split(draws([(p, one, day) for p in parts]), 2, axis=1)
                k = 2 * (S - 1)
                rows.append([src, arm, 8, "gap_merged", *band(backtest(np.c_[a[:, k : k + 2], b[:, k : k + 2]])["gap"])])
                for name, m in (("equal", one == SAME[0]), ("other", one != SAME[0])):  # not planned
                    a, b = np.split(draws([(p[m], series[m], day[m]) for p in parts]), 2, axis=1)
                    for k in range(1, S):
                        c = slice(2 * k, 2 * k + 2)
                        rows += [[src, arm, C.STAGES[k - 1], f"{n}_{name}", *band(v)]
                                 for n, v in backtest(np.c_[a[:, c], b[:, c]]).items() if n in ("train", "held", "gap")]
            gi, go = inn[:, 2 * S :], out[:, 2 * S :]
            r = go - gi
            for j, m in enumerate(C.GRID):
                rows.append([src, arm, 8, f"optimism_{m}", *band(r[:, j])])
            for name, q in (("in", gi), ("out", go)):
                k = kink(q)
                for j in range(8):
                    rows.append([src, arm, 8, f"kink_{name}_{8 - j}", *band(k[:, j])])
                rows.append([src, arm, 8, f"kink_{name}_excess", *band(k[:, 0] - k[:, 1:].max(1))])
            at = {m: r[:, C.GRID.index(m)] for m in (36, 40, 44)}  # 28, 32 and 36 hours before 16:00
            rows.append([src, arm, 8, "patch", *band(at[40] - (at[36] + at[44]) / 2)])
            y = draws([(v, later_series, later_day) for v in future])
            rows.append([src, arm, 8, "later", *band(cut(y[:, 0], y[:, 1]))])
            rows += [[src, arm, 8, n, *band(y[:, i])] for i, n in enumerate(("later_early", "later_late"))]
            if src == "gfc12":
                m = ~np.isin(later_series, SAME)
                y = draws([(v[m], later_series[m], later_day[m]) for v in future])
                rows.append([src, arm, 8, "later_other", *band(cut(y[:, 0], y[:, 1]))])
        rows.append([src, "early", 8, "growth", *band(gap["early", S - 1] - gap["early", 1])])
        rows.append([src, "random", 8, "ratio", *band(np.abs(gap["random", S - 1]) / np.abs(gap["early", S - 1]))])
    d = pd.DataFrame(rows, columns=["src", "arm", "passes", "metric", "value", "lo", "hi", "min_run", "max_run"])
    TABLES.mkdir(parents=True, exist_ok=True)
    d.to_csv(TABLES / "confirm.csv", index=False, float_format="%.6g")
    v = d.set_index(["src", "arm", "passes", "metric"])
    for src in C.FOLDER:
        g = [v.loc[(src, a, 8, "gap")] for a in C.ARMS]
        k = [v.loc[(src, "early", 8, f"kink_in_{h}"), "value"] for h in range(8, 0, -1)]
        stands_out = v.loc[(src, "random", 8, "kink_in_excess"), "lo"] > 0
        print(src, {
            "C1": bool(g[0].lo > 0), "C2": bool(g[1].hi < 0), "C3": bool(abs(g[2].value) < abs(g[0].value) / 2),
            "C4": v.loc[(src, "early", 8, "growth"), ["value", "lo", "hi"]].tolist(),
            "C5": [bool(np.argmax(k) == 0), not stands_out], "C6": v.loc[(src, "early", 8, "patch"), ["value", "lo", "hi"]].tolist(),
        })


if __name__ == "__main__":
    main()
