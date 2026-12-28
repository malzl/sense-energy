"""Reconstruct the alternate score bound and the calendar-matched sensitivity analysis."""

import numpy as np
import pandas as pd
from analyse import DEST, ALPHA
from diagnosis import distance, boundary, contrast
import sys


def clip_check(sources):
    rows = []
    for src in sources:
        for size, seed in [("tiny", 342), ("mini", 594)]:
            for task in ["history", "issue", "scale"]:
                with np.load(DEST / f"alloc_{src}_{size}_{seed}_{task}_random.npz") as d:
                    y = d["cr_16"][d["train"]]
                    v = contrast(y, d["bit"][d["train"]])
                n = len(v)
                c = boundary(n, ALPHA)
                area, order, path = distance(v, c, True)
                widths = order - np.r_[order[1:], 0]
                prefix = ((path - c) * widths)[::-1].cumsum().max(initial=0.0)
                # Check the tail integral with a direct calculation on the unsorted vector.
                check = max((np.clip(v, -t, t).sum() - c * t) for t in (0.0, *np.unique(order)))
                np.testing.assert_allclose(check, prefix, atol=1.0e-9)
                assert area + 1.0e-9 >= prefix
                rows.append(
                    dict(data=src, model=size, design=task, area=area / n, clipped=check / n)
                )
    out = pd.DataFrame(rows)
    out.to_csv(DEST / "clipped.csv", index=False)
    print("Maximum difference from optimal clipping", abs(out.area - out.clipped).max())


def gain(a):
    x, y = a.reshape(-1, 2).mean(0)
    return 100 * (1 - y / x)


def folds(sources, complete):
    rows = []
    for src in sources:
        train = []
        test = []
        later = []
        for seed in range(840, 845):
            f = DEST / f"future_{src}_tiny_{seed}_issue_random_future_folds_early.npz"
            if not f.exists():
                assert not complete
                continue
            with np.load(f) as z:
                d = dict(z)
            sel = d["train"]
            expected = np.array_split(np.random.default_rng(411089).permutation(len(sel)), 5)
            np.testing.assert_array_equal(np.flatnonzero(~sel), np.sort(expected[seed - 840]))
            if seed == 840:
                base = d
            for key in [
                "day",
                "site",
                "group",
            ]:
                np.testing.assert_array_equal(base[key], d[key])
            cr = d["cr_16"]
            b = d["future_cr_16"]
            assert b.shape==({"uci":27760,"sense":19950}[src],2)
            assert np.isfinite(cr).all() and np.isfinite(b).all()
            assert d["tagged"].sum() == sel.sum() - round(0.8 * sel.sum())
            train.append(np.where(sel[:, None, None], cr, np.nan))
            test.append(np.where(~sel[:, None, None], cr, np.nan))
            later.append(b)
            rows.append(
                dict(
                    data=src,
                    fold=seed - 839,
                    n_pairs=len(sel),
                    n_fit=sel.sum(),
                    n_withheld=(~sel).sum(),
                    n_later=len(b),
                    reused=gain(cr[sel]),
                    unseen=gain(cr[~sel]),
                    later=gain(b),
                )
            )
        if len(train) == 5:
            assert np.all(np.isfinite(train).sum(0) == 4)
            assert np.all(np.isfinite(test).sum(0) == 1)
            from application import weights
            y0=np.nanmean(train,0)
            y1=np.nanmean(test,0)
            vals=np.concatenate([y0,y1],axis=2).reshape(-1,4)
            groups=np.repeat(d['group'],2)
            elapsed=d['day'].flatten()
            extra={}
            for days in [14,28]:
                sums=weights(groups,elapsed,vals,block=days)
                delta=100*(sums[:,1]/sums[:,0] - sums[:,3]/sums[:,2])
                extra[f'low{days}'],extra[f'high{days}']=np.percentile(delta,[2.5,97.5])
            bysite=[gain(y1[d['site']==v])-gain(y0[d['site']==v]) for v in set(d['site'])]
            leaveout=[gain(y1[d['group']!=v])-gain(y0[d['group']!=v]) for v in set(d['group'])]
            rows.append(
                dict(
                    data=src,
                    fold=0,
                    shift=gain(y1)-gain(y0),positive=sum(z>0 for z in bysite),nseries=len(bysite),
                    leave_min=min(leaveout),leave_max=max(leaveout),**extra,
                    n_pairs=len(sel),
                    n_fit=4 * len(sel),
                    n_withheld=len(sel),
                    n_later=5 * len(b),
                    reused=gain(np.nanmean(train, 0)),
                    unseen=gain(np.nanmean(test, 0)),
                    later=gain(np.mean(later, 0)),
                )
            )
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    if complete:
        out.to_csv(DEST / "refits.csv", index=False)


if __name__ == "__main__":
    panels = ["uci", "noaa", "sense"]
    clip_check(panels)
    folds([k for k in panels if k != "noaa"], "--complete" in sys.argv)
