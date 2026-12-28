"""Evaluate the same finite predictive distributions that select the heat shift.
Run from the repository root with the case inputs and cached native forecasts in place.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REV = HERE.parent / "revision"
sys.path.insert(0, str(REV))
from chronological import sequential  # noqa: E402
from decisions import TREE, TYPE, best, dot, meta, paired, summarize  # noqa: E402
from heat import inputs, profile  # noqa: E402
from study import acute, native, native13, paths, readmodel, w  # noqa: E402


def score(y, draws):
    """CRPS of each equally weighted empirical distribution, in kW."""
    m = draws.shape[-1]
    weight = (2 * np.arange(1, m + 1) - m - 1) / (m * m)
    z = np.abs(draws - y[..., None]).mean(-1) - np.sort(draws, axis=-1) @ weight
    assert np.min(z) > -1.0e-7
    a = draws.reshape(-1, m)[:8]
    check = np.abs(a - y.flatten()[:8, None]).mean(-1) - 0.5 * np.abs(
        a[:, :, None] - a[:, None, :]
    ).mean((1, 2))
    np.testing.assert_allclose(z.flatten()[:8], check, atol=1.0e-8)
    return z.mean(1)


def distribution_checks(q, levels, rank, truth, x0, thermal, cop, offset, rates):
    """Reuse the 28 weather paths and donor pairings when refining within each rank."""
    for reps in (1, 20):
        m = 28 * reps
        grid = (np.arange(m) + 0.5) / m
        rng = np.random.default_rng(413)
        a = np.empty((len(q), 33))
        b = np.empty_like(a)
        scores = np.empty((len(q), 2))
        for i in range(0, len(q), 32):
            sl = slice(i, i + 32)
            ix = rank[sl]
            if reps > 1:
                subranks = rng.random((*ix.shape, reps), dtype=np.float32).argsort(-1)
                ix = (ix[..., None] * reps + subranks).reshape(len(ix), 48, m)
            np.testing.assert_array_equal(
                np.sort(ix, axis=-1), np.broadcast_to(np.arange(m), ix.shape)
            )
            raw = 2 * np.take_along_axis(w.interpolate(grid, levels, q[sl]), ix, axis=2)
            shifted = raw + np.repeat(offset[sl], reps, axis=2)
            scores[sl, 0] = score(x0[sl], raw)
            scores[sl, 1] = score(truth[sl], shifted)

            def flatten(x, sl=sl, reps=reps):
                return np.repeat(x[sl].transpose(0, 2, 1), reps, axis=1).reshape(-1, 48)

            z = shifted.transpose(0, 2, 1).reshape(-1, 48)
            h, c = flatten(thermal), flatten(cop)
            r = np.repeat(rates[sl], m)
            net = np.empty((len(z), 33))
            for rate in np.unique(r):
                which = r == rate
                net[which] = sequential(z[which], h[which], c[which], rate)
            a[sl] = net.reshape(-1, m, 33).mean(1)
            b[sl] = w.mass(w.timing(z), 4)[:, :33].reshape(-1, m, 33).mean(1)
        yield f"Chronos 103 x {m}", scores, best(a), best(b)


def run():
    sites, e, fy, t, tc = inputs()
    _, test, all_days = w.panel()
    s = all_days[all_days.j.isin(acute)]
    sub = s[s.j.isin(sites)]
    site = sub.j.to_numpy()
    day = sub.d.to_numpy()
    x0 = 2 * w.y[day, site]
    raw, rank = paths(test, sub, native13(test, s))
    q, levels = native("slots", s)
    pos = s.index.get_indexer(sub.index)
    assert pos.min() >= 0
    q = q[pos]
    np.testing.assert_allclose(
        raw,
        np.take_along_axis(
            w.interpolate(w.GRID, w.TAU, q[..., np.searchsorted(levels, w.TAU)]), rank, axis=2
        ),
    )
    draws = {
        "Chronos": 2 * raw,
        TREE: 2 * paths(test, sub, readmodel(w.MODELS[TREE]))[0],
        "analogue": np.empty((len(sub), 48, 28)),
    }
    for i, (d, j) in enumerate(zip(day, site, strict=True)):
        donors = np.flatnonzero(w.valid[: d - 1, j] & (TYPE[: d - 1] == TYPE[d]))[-28:]
        assert len(donors) == 28 and donors.max() <= d - 2
        draws["analogue"][i] = 2 * w.y[donors, j].T
    truth = np.zeros_like(x0)
    offset = np.zeros_like(draws["Chronos"])
    thermal = np.zeros_like(offset)
    cop_values = np.zeros_like(offset)
    rates = np.zeros(len(day))
    value = {k: np.zeros((len(day), 33)) for k in draws}
    achieved = np.zeros_like(value["Chronos"])
    for j in sites:
        sel = site == j
        days = day[sel]
        (lost, h, cop), _, convert = profile(e.loc[j], fy, t[j], tc[:, j])
        rate = 0.25 * h[fy].max()
        truth[sel] = x0[sel] + lost[days] + h[days] / cop[days]
        achieved[sel] = sequential(truth[sel], h[days], cop[days], rate)
        library = fy & ~w.clock
        history = tc[library, j]
        now = tc[days, j]
        closest = np.square(now[:, None] - history[None]).mean(-1).argsort(1, kind="stable")[:, :28]
        order = np.random.default_rng(413 + int(j)).random(closest.shape).argsort(1)
        error = (t[j][library] - history)[np.take_along_axis(closest, order, axis=1)]
        a, b, c = convert((now[:, None] + error).reshape(-1, 48))
        rates[sel] = rate
        thermal[sel] = b.reshape(-1, 28, 48).transpose(0, 2, 1)
        cop_values[sel] = c.reshape(-1, 28, 48).transpose(0, 2, 1)
        offset[sel] = (a + b / c).reshape(-1, 28, 48).transpose(0, 2, 1)
        for k, raw in draws.items():
            load = raw[sel].transpose(0, 2, 1).reshape(-1, 48)
            value[k][sel] = (
                sequential(load + a + b / c, b, c, rate).reshape(len(days), 28, 33).mean(1)
            )
    windows = {k: best(v) for k, v in value.items()}
    select = np.ones(len(sub), bool)
    info = meta(sub, select)
    assert (info["records"], info["hospitals"], info["trusts"]) == (1789, 6, 5)
    results = {}
    check = (
        pd.read_csv(REV / "chronological.csv")
        .query("scenario=='joint' and group=='acute' and sample=='all'")
        .set_index("rule")
    )
    shifts = np.arange(33)
    overlap = np.maximum(0, 8 - np.abs(shifts[:, None] - shifts[None, :])) / 2
    for k, p in windows.items():
        gain = dot(p, achieved)
        m = {
            "base_crps_kw": score(x0, draws[k]),
            "electrified_crps_kw": score(truth, draws[k] + offset),
            "reduction_pct": 100 * gain / truth.max(1),
            "reduction_kw": gain,
            "increase_pct": 100 * dot(p, achieved < -1e-7),
        }
        results[k] = m
        for metric, ref in [
            ("reduction_pct", "reduction"),
            ("reduction_kw", "saved_kw"),
            ("increase_pct", "worse"),
        ]:
            np.testing.assert_allclose(
                summarize(sub, select, m[metric])[0], check.loc[k, ref], rtol=1e-7
            )
    for label, scores, p, peak in distribution_checks(
        q, levels, rank, truth, x0, thermal, cop_values, offset, rates
    ):
        gain = dot(p, achieved)
        windows[label] = p
        results[label] = {
            "base_crps_kw": scores[:, 0],
            "electrified_crps_kw": scores[:, 1],
            "reduction_pct": 100 * gain / truth.max(1),
            "reduction_kw": gain,
            "increase_pct": 100 * dot(p, achieved < -1e-7),
        }
        windows[label + " peak timing"] = peak
        results[label + " peak timing"] = {
            "reduction_pct": 100 * dot(peak, achieved) / truth.max(1),
            "increase_pct": 100 * dot(peak, achieved < -1e-7),
        }
    rows = []
    for k, res in results.items():
        for label, x in res.items():
            ref = results["Chronos"][label]
            delta = paired(sub, select, (ref - x)[:, None]).iloc[0]
            rows.append(
                dict(
                    **info,
                    model=k,
                    outcome=label,
                    estimate=summarize(sub, select, x)[0],
                    chronos_minus_model=delta.delta,
                    lo=delta.lo,
                    hi=delta.hi,
                )
            )
        if k != "Chronos":
            x = dot(windows["Chronos"] @ overlap, windows[k])
            rows.append(
                dict(
                    **info,
                    model=k,
                    outcome="overlap_with_chronos_hours",
                    estimate=summarize(sub, select, x)[0],
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "draft/supplementary_data_2.csv", index=False, float_format="%.9g")
    print(df.iloc[:, 5:].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
