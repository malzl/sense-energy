"""Audit every constant window of the two-duration menu on each protected ensemble."""

from repair import cached, KEY, laws, configure, targets, comparisons, grams, ROOT
from budgeted import floor
from windows import action, select
from provision import weighted_quantiles, score
import pandas as pd
import numpy as np


def audit(task):
    _, (meta, h, y) = cached(task, "chronos")
    weights = pd.read_csv(ROOT / f"{task}_chronos_budget_weights.csv")
    w = weights.loc[weights.method == "joint_fit", list(KEY)].to_numpy().ravel()
    assert abs(w.sum() - 1) < 1.0e-7 and min(w) >= 0
    w = w / w.sum()
    levels = np.array([0.50, 0.75, 0.9, 0.95])
    reforecast = []
    changed = 0
    worst = 0.0
    gain = []
    scores = []
    for lo in range(0, len(y), 96):
        z = h[lo : lo + 96]
        p0 = action(z)
        assert p0.shape[2] == 332
        f = floor(z, 0.4)
        limit = np.nextafter(z.max(-1) - f, np.inf)
        values = []
        e = np.zeros_like(p0.mean(1))
        for weight, z1 in zip(w, laws(z, limit, lo + 1709), strict=True):
            np.testing.assert_array_equal(np.sort(z, 1), np.sort(z1, 1))
            np.testing.assert_array_equal(z.max(-1), z1.max(-1))
            np.testing.assert_allclose(floor(z1, 0.4), f, rtol=0.0, atol=1.0e-11)
            p = action(z1)
            worst = max(worst, abs(p - p0).max())
            np.testing.assert_allclose(p, p0, atol=1.0e-11, rtol=0.0)
            e += weight * p.mean(1)
            values.append(targets(z1))
        chosen = select(e)
        changed += np.sum(chosen != select(p0.mean(1)))
        truth = action(y[lo : lo + 96])
        gain.append(truth[np.arange(len(z)), chosen])
        v = np.stack(values, 1)
        reforecast.append(weighted_quantiles(v[..., 2], w, levels))
        a = np.ascontiguousarray(v.transpose(0, 3, 1, 2))
        a.sort(-1)
        M = grams(a, targets(y[lo : lo + 96]))
        scores.append(100 * np.einsum("j,ihjk,k->ih", w, M, w))
    assert changed == 0
    sim = np.concatenate(scores)
    t = targets(y)[:, 2]
    base = targets(h)[:, :, 2]
    q0 = np.sort(base, axis=1)[:, np.ceil(levels * base.shape[1]).astype(int) - 1]
    result = {
        "history": score(q0, t, levels),
        "direct": score(np.concatenate(reforecast), t, levels),
    }
    tab = comparisons(task, meta, result, 14).replace(
        {"method": {"direct": "budget"}, "ref": {"direct": "budget"}}
    )
    tab["skill"] = 100 * (1 - tab["mean"] / tab.ref_mean.replace({0: np.nan}))
    tab.to_csv(ROOT / f"{task}_budget_provision.csv", index=False)
    t = tab.query('ref=="history" and method=="budget" and metric=="pinball_90"').iloc[0]
    risk = (
        pd.read_csv(ROOT / f"{task}_chronos_budget.csv")
        .query('ref=="history" and method=="joint_fit" and metric=="ramp"')
        .iloc[0]
    )
    actual = pd.Series(sim[:, 2]).groupby(meta.j).mean().mean()
    np.testing.assert_allclose(actual, risk["mean"], atol=1.0e-8, rtol=0.0)
    event = pd.Series(np.concatenate(gain) * 100).groupby(meta.j).mean().mean()
    return dict(
        task=task,
        origins=len(h),
        members=h.shape[1],
        proposals=len(w),
        actions=332,
        combinations=len(h) * h.shape[1] * len(w) * 332,
        changed=changed,
        maximum_error=worst,
        realised=event,
        ramp_crps=actual,
        loss90_skill=t.skill,
        loss90_low=t.low,
        loss90_high=t.high,
    )


if __name__ == "__main__":
    configure()
    rows = []
    for task in (
        "proenfo_gfc12",
        "proenfo_gfc14",
        "proenfo_gfc17",
        "ercot_1H",
        "entsoe_1H",
        "neso",
        "europe",
    ):
        rows.append(audit(task))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "budget_audit.csv", index=False)
