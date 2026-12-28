"""Short 2024 panel. Paired trust and joint trust/date uncertainty, all schedules."""

import time

import numpy as np
import pandas as pd
from grid import DEST, END, SCHEDULE, load
from stream import RAM
from summarise import publish, read


def table(ids, x, arm, ref, trust):
    lead = [f"elapsed_day_{k}" for k in range(1, 8)] + [f"calendar_day_{k}" for k in range(1, 8)]
    n = len(np.unique(trust))
    assert n == 15
    rng = np.random.default_rng(20261222)
    tw = rng.exponential(size=(3999, n))[:, trust]
    ix = (ids - ids.min()) // 672
    dw = rng.exponential(size=(3999, ix.max() + 1))
    v = np.concatenate([x[:, :, :, :5, :2].sum(3, keepdims=True), x[:, :, :, 5:, :2]], axis=3)
    assert len(lead) == v.shape[3]
    block = np.zeros((dw.shape[1], *v.shape[1:]), "d")
    np.add.at(block, ix, v)
    rows = []
    for c, step in enumerate(SCHEDULE):
        w = block[:, :, c]
        combined = (dw @ w.reshape(len(w), -1)).reshape(3999, *w.shape[1:])
        for j, k in enumerate(lead):
            if j >= 7 and c > 0:
                continue
            total = w[:, :, j].sum(0)
            take = total[:, 0] > 0
            if not take.any():
                continue
            obs = total[take, 1] / total[take, 0]
            m = combined[:, take, j]
            joint = m[:, :, 1] / m[:, :, 0]
            weights = tw[:, take]
            weights = weights / weights.sum(1, keepdims=True)
            fixed = np.quantile(weights @ obs, [0.025, 0.975])
            both = np.quantile((weights * joint).sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    model=arm,
                    reference=ref,
                    baskets=len(ids),
                    lead=k,
                    refresh_minutes=30 * step if j < 7 else "16:30",
                    sites=int(take.sum()),
                    trusts=len(np.unique(trust[take])),
                    date_blocks=int((w[:, :, j, 0].sum(1) > 0).sum()),
                    crps_pct=100 * obs.mean(),
                    trust_lo95=100 * fixed[0],
                    trust_hi95=100 * fixed[1],
                    joint_lo95=100 * both[0],
                    joint_hi95=100 * both[1],
                )
            )
    return rows


def produce():
    rows = []
    a = load("visit")
    for prefix in ["strict_all_0_", "strict_trust_0_", "", "rotate_", "full_"]:
        root = RAM / "scores"
        ref = prefix + "visit"
        ids, x = read(root / ref)
        if x is None:
            continue
        rows.extend(table(ids, x, ref, "", a["trust"]))
        for key in ["visits", "stale"]:
            arm = prefix + key
            dates, z = read(root / arm)
            if z is None:
                continue
            rows.extend(table(dates, z, arm, "", a["trust"]))
            common, ia, ib = np.intersect1d(ids, dates, return_indices=True)
            if not len(common):
                continue
            diff = z[ib].copy()
            np.testing.assert_array_equal(diff[..., 0], x[ia, ..., 0])
            diff[..., 1] -= x[ia, ..., 1]
            rows.extend(table(common, diff, arm, ref, a["trust"]))
    if rows:
        publish(pd.DataFrame(rows), DEST / "visit_intervals.csv")
        print(time.strftime("%FT%TZ", time.gmtime()), len(rows), "rows", flush=True)


if __name__ == "__main__":
    while True:
        t = time.time()
        produce()
        if t >= END + 180:
            break
        time.sleep(max(5, min(1200, END + 200 - time.time())))
