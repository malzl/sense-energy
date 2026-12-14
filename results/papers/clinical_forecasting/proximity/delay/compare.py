"""Simulate delayed target readings and current neighbouring meters in the pooled ridge model."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PEERS = Path("results/papers/clinical_forecasting/proximity/peers").resolve()
sys.path.insert(0, str(PEERS))
import transfer as R  # noqa: E402

np, pd = R.np, R.pd


def local(ix, h, t, ref, holiday, week, dates):
    """The target profile uses seven complete days through midnight on the issue date."""
    d = ix - 1
    history = h[ix[:, None] - np.arange(8, 1, -1)].transpose(0, 2, 1, 3).copy(order="C")
    scale = np.maximum(0.01, history.mean((2, 3)))

    def norm(a):
        return np.clip(a / scale[..., None], 0, 4)

    base = norm(ref[ix])
    b = norm(history[:, :, -1])
    old = norm(history[:, :, 1])
    recent = norm(history.mean(3)[:, :, ::-1])
    wk = week[d[:, None] - np.arange(1, 8)]
    contrast = (recent * (wk[:, None, :] < 5)).sum(2) / 5 - (recent * (wk[:, None, :] >= 5)).sum(
        2
    ) / 2
    phi = 2 * np.pi * dates[ix].dayofyear.to_numpy() / 365.25
    cal = np.column_stack(
        (
            np.eye(7)[week[ix]],
            holiday[ix],
            holiday[d],
            week[d] >= 5,
            holiday[ix - 7],
            np.sin(phi),
            np.cos(phi),
        )
    )
    cal = np.broadcast_to(cal[:, None, :], scale.shape + (cal.shape[1],))
    temps = t[ix].reshape(*scale.shape, 4, 12).mean(3)
    prior = np.stack([t[ix - j].mean(2) for j in range(1, 8)], axis=2)
    change = temps.mean(2) - prior.mean(2)
    cov = np.stack(
        (
            temps.mean(2),
            np.maximum(temps.mean(2) - 18, 0),
            np.maximum(12 - temps.mean(2), 0),
            change,
            change * contrast,
            np.abs(change),
            contrast,
            prior[:, :, 0],
        ),
        axis=-1,
    )
    blocks = [b, old, base, recent, cal, cal[:, :, :10] * contrast[..., None], temps, cov]
    return np.concatenate(blocks, axis=-1), scale, base


def summaries(y, ref, clock, ix, ntrain, z):
    """Mean departures from four previous weeks, plus a ramp within each issue-day band."""
    dev = (y[:, :, :33] - ref[:, :, :33]) / np.maximum(ref.mean(2), 0.01)[:, :, None]
    slopes = []
    for left, right in R.BANDS:
        half = (right - left) // 2
        slopes.append(
            dev[:, :, right - half : right].mean(2) - dev[:, :, left : left + half].mean(2)
        )
    raw = np.concatenate([z.transpose(0, 2, 1), np.stack(slopes, 2).clip(-1, 1)], axis=2)
    raw[clock] = np.nan
    ok = np.isfinite(raw).all(2)
    # A donor must have original observations at every issue-day half-hour.
    assert np.isfinite(y[:, :, :33][ok]).all()
    bounds = [0] + sorted(range(ntrain, 0, -28)) + [len(ix)]
    out = np.empty_like(raw[ix])
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        prior = raw[28 : ix[start] - 1]
        mu = np.nan_to_num(np.nanmean(prior, axis=0))
        sd = np.nan_to_num(np.maximum(0.03, np.nanstd(prior, axis=0)), nan=0.2)
        out[start:stop] = np.nan_to_num((raw[ix[start:stop] - 1] - mu) / sd).clip(-4, 4)
    return out, ok[ix - 1]


def donor_means(vals, valid, dist, external):
    n = len(dist)
    order = np.random.default_rng(413).permutation(n)
    shuffled = dist[np.ix_(order, order)]
    # For each source centroid retain its first eligible site in stable roster order.
    earlier = np.tril(dist == 0, -1)
    out = {}
    for name in ("near", "mean", "permuted", "external"):
        allowed = external if name == "external" else dist > 0
        assert not allowed.diagonal().any()
        score = shuffled if name == "permuted" else dist
        good = valid[:, None, :] & allowed[None, :, :]
        distinct = good & ~(good @ earlier.T)
        if name == "mean":
            chosen = distinct
        else:
            ids = np.argsort(np.where(distinct, score[None, :, :], np.inf), axis=2, kind="stable")[
                :, :, :4
            ]
            chosen = np.zeros_like(good)
            np.put_along_axis(chosen, ids, True, axis=2)
            chosen &= distinct
        assert not np.any(chosen & ~good) and not np.any(chosen & (chosen @ earlier.T))
        count = chosen.sum(2)
        assert np.all((count == 0) | (count >= 4))
        out[name] = (chosen.astype(float) @ vals) / np.maximum(1, count[:, :, None])
        if name == "near":
            print("No eligible donors on dates", (count.max(1) == 0).sum(), flush=True)
    return out


def main():
    a, r = R.load_panel()
    r = r.sort_values("j")
    assert np.array_equal(r.j, np.arange(77)) and r.site.is_unique
    day, y, h, temp, clock, hol, week, eligible = R.arrays(a, r)
    ref, z = R.anomaly(y, h, clock)
    ix = np.flatnonzero(day >= R.TRAIN)
    ntrain = int(np.sum(day[ix] < R.TEST))
    assert day[ix[ntrain - 2]] == pd.Timestamp("2025-05-30")
    cases = R.test_cases(1)
    panel = R.Panel(cases, a, r, block_days=14)
    d = day[ix].get_indexer(cases.day)
    j = cases.j.to_numpy()
    assert d.min() == ntrain and eligible[ix[d], j].all()
    assert len(panel.y) == 1199016
    archived = pd.read_parquet(R.OUT / "inputs/delay.parquet")
    np.testing.assert_array_equal(archived["last"], (ix[d] - 1) * 48 - 1)
    np.testing.assert_array_equal(archived["j"], j)
    c = np.vstack((np.zeros(len(r), int), np.cumsum(np.isfinite(a["y"]), axis=0)))
    end = (ix - 1) * 48
    midnight = (c[end] - c[end - 336] >= 269) & (c[end] > c[end - 48])
    # Original matched test sample and sensitivity restricted to midnight eligibility.
    good = midnight[d, j]
    strict_panel = R.Panel(cases[good].reset_index(drop=True), a, r, block_days=14)
    mask = good[panel.case]
    np.testing.assert_array_equal(strict_panel.y, panel.y[mask])
    raw = y[ix]
    usable = midnight & np.isfinite(raw).all(2) & ~clock[ix, None]
    print(
        "Training profiles and fully eligible slots",
        int(usable[: ntrain - 1].sum()),
        len(strict_panel.y),
        flush=True,
    )
    vals, valid = summaries(y, ref, clock, ix, ntrain, z)
    own = vals[:, :, :4]
    timely = R.design(ix, h, temp, ref, hol, week, day, own)
    late = local(ix, h, temp, ref, hol, week, day)
    # Test every issue date. Spacing the perturbations by 29 days keeps them
    # outside the previous 28 days of the other test cases in the same batch.
    for offset in range(29):
        batch = ix[offset::29]
        changed = h.copy()
        changed[batch - 1, :, :33] = -999.0
        checked = ref.copy()
        checked[batch] = np.median(
            np.stack([changed[batch - lag] for lag in (7, 14, 21, 28)]), axis=0
        )
        check = local(batch, changed, temp, checked, hol, week, day)
        for expected, got in zip(late, check, strict=True):
            np.testing.assert_array_equal(expected[offset::29], got)
    print(
        "All local inputs, profiles and scales passed replacement of the withheld 33 readings",
        flush=True,
    )
    extra = donor_means(vals, valid, *R.locations(r))
    scores = {}
    for model in ("late", "near", "mean", "permuted", "external", "timely", "timely_near"):
        x, scale, base = timely if model.startswith("timely") else late
        if model in extra or model == "timely_near":
            x = np.concatenate((x, extra["near" if model == "timely_near" else model]), axis=-1)
        target = np.clip(raw / scale[..., None], 0, 4) - base
        pred = R.forecast(x, target, usable, ntrain)
        loss, n_fallback = R.evaluate(pred, scale, raw, base, usable, panel, d, j, ntrain)
        scores[model] = loss
        print(model, panel.scaled(loss), n_fallback, flush=True)
    contrasts = [
        ("late", "timely"),
        ("near", "late"),
        ("mean", "late"),
        ("permuted", "late"),
        ("external", "late"),
        ("near", "mean"),
        ("near", "permuted"),
        ("timely_near", "timely"),
    ]
    rows = []
    for group, p, keep in (("paper", panel, slice(None)), ("midnight", strict_panel, mask)):
        score = {k: p.scaled(v[keep]) for k, v in scores.items()}
        cost = score["late"] - score["timely"]
        for model, refname in contrasts:
            ci = p.paired(scores[model][keep], scores[refname][keep], draws=3999, seed=413)
            np.testing.assert_allclose(ci["change"], score[model] - score[refname], atol=1.0e-10)
            recovered = 100 * (score["late"] - score[model]) / cost if refname == "late" else np.nan
            rows.append(
                dict(
                    sample=group,
                    model=model,
                    reference=refname,
                    crps=score[model],
                    reference_crps=score[refname],
                    slots=len(p.y),
                    dates=len(np.unique(p.day)),
                    train_profiles=int(usable[: ntrain - 1].sum()),
                    recovered_pct=recovered,
                    **ci,
                )
            )
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False), flush=True)
    result.to_csv(HERE / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
