"""Exploratory development study of lasting steps in half-hourly net imports.

Run from repository root with .venv/bin/python -B code/scripts/icml_2027/switches.py.
Pass --min42 for the initial shorter-history screen.
Only the aggregate tables are written. No equipment state is observed.
"""

import argparse
import os

# Bound native CPU pools before importing scientific packages.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from zipfile import ZipFile

import numpy as np
import pandas as pd
from experiments import CLOCK, OUT, panel, valid
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from split import OLD, reserved


def inputs(source):
    if source == "uci":
        dates, y, group, active, first = panel("uci", final=False)
        assert y.shape[1:] == (64, 48) and dates.max() == pd.Timestamp("2013-12-30")
        return dates, y, group, active, first, None
    # The Fortran-ordered building panel is column contiguous. Read only the
    # development time prefix of each non-reserved column.
    roster = pd.read_csv(OLD / "roster.csv", usecols=["j", "trust", "chp"]).sort_values("j")
    select = roster.loc[~reserved(roster.trust)]
    dates = pd.date_range("2022-12-07", "2025-05-30")
    with np.load(OLD / "panel.npz") as f:
        assert np.array_equal(
            f["wall"][: 48 * len(dates)],
            pd.date_range(dates[0], periods=48 * len(dates), freq="30min").asi8,
        )
    with ZipFile(OLD / "panel.npz") as z, z.open("y.npy") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        (length, width), column, dtype = np.lib.format.read_array_header_1_0(f)
        assert column and width == 77 and dtype == np.dtype("float32")
        start = f.tell()
        ys = []
        for j in select.j:
            f.seek(start + int(j) * length * dtype.itemsize)
            ys.append(
                np.frombuffer(f.read(len(dates) * 48 * dtype.itemsize), dtype).reshape(-1, 48)
            )
    y = np.stack(ys, axis=1).astype(float)
    group = pd.factorize(select.trust)[0]
    assert len(select) == 55 and len(np.unique(group)) == 14
    return (
        dates,
        y,
        group,
        ~dates.isin(pd.to_datetime(CLOCK)),
        pd.Timestamp("2024-06-01"),
        select.chp.to_numpy(),
    )


def past(x, n):
    """Include the n calendar days ending two days before the target."""
    return pd.DataFrame(x).shift(2).rolling(n, min_periods=1)


def take(x, i):
    return np.take_along_axis(x, i[..., None], axis=-1)[..., 0]


def dynamics(y, t):
    # Exclude both observations which define the jump. Check the readings
    # 60 and 90 minutes later against the average 60 and 90 minutes before.
    delta = take(y, t) - take(y, t - 1)
    before = (take(y, t - 2) + take(y, t - 3)) / 2
    later = np.stack([take(y, t + k) - before for k in (2, 3)], -1)
    step = np.sign(delta)[..., None] * later
    return delta, step.min(-1)


def match(y, ok, large, slots, delta, step, day0, same_max):
    # Match the closest earlier non-event day (within 26 weeks), at the same
    # meter, slot, weekday and direction. In sensitivity require the ordinary
    # day's largest interior change to occur at exactly that slot too.
    a, b = np.where(large & ok & (np.arange(len(ok))[:, None] >= day0))
    i = slots[a, b]
    hist = a[:, None] - 7 * np.arange(1, 27)
    assert hist.min() >= 0
    j = b[:, None]
    dt = y[hist, j, i[:, None]] - y[hist, j, i[:, None] - 1]
    sel = ok[hist, j] & ~large[hist, j] & (dt * delta[a, b, None] > 0)
    if same_max:
        sel &= slots[hist, j] == i[:, None]
    keep = sel.any(axis=1)
    donor = hist[np.arange(len(a)), sel.argmax(axis=1)][keep]
    a, b, i = a[keep], b[keep], i[keep]
    assert ((a - donor) % 7 == 0).all() and (donor < a).all()
    d2, s2 = dynamics(y[donor, b], i)
    d1, s1 = delta[a, b], step[a, b]
    assert (d2 * d1 > 0).all()
    p1 = s1 >= 0.5 * abs(d1)
    p2 = s2 >= 0.5 * abs(d2)
    # Subtract the ordinary day's signed movement at each horizon before
    # checking the half-height criterion to account for shared schedule.
    diff = y[a, b] - y[donor, b]
    # The difference can reverse sign. Retain the focal day's sign.
    before = (take(diff, i - 2) + take(diff, i - 3)) / 2
    adj = np.minimum(*[(take(diff, i + k) - before) * np.sign(d1) for k in (2, 3)])
    return (
        a,
        b,
        dict(
            lasting=p1,
            control_lasting=p2,
            difference=p1.astype(float) - p2,
            lasting_after_subtraction=adj >= 0.5 * abs(d1),
            up=d1 > 0,
            control_at_event_cutoff=s2 >= 0.5 * abs(d1),
        ),
    )


def aggregate(a, b, groups, day0, values, flag=None):
    """Observation-weighted rates with paired trust and calendar multipliers.

    Matching and fitted predictions are held fixed. The cluster for a pair
    is the focal event block. Reused control dates add dependence.
    """
    group = groups[b]
    period = (a - day0) // 14
    rng = np.random.default_rng(20261218)
    k = groups.max() + 1
    n = period.max() + 1

    def pool(mask):
        z = np.column_stack([np.ones(len(a)), *values.values()])[mask]
        sums = np.zeros((k, n, z.shape[1]))
        np.add.at(sums, (group[mask], period[mask]), z)
        v = np.einsum("ig,ib,gbt->it", wg, wt, sums, optimize=True)
        return v[:, 1:] / v[:, :1]

    wg = rng.exponential(size=(2001, k))
    wt = rng.exponential(size=(2001, n))
    wg[0] = 1
    wt[0] = 1
    result = {}
    if flag is None:
        z = pool(np.ones(len(a), bool))
        result = dict(zip(values, z.T, strict=True))
    else:
        pos, neg = pool(flag[b]), pool(~flag[b])
        for key, x, y in zip(values, pos.T, neg.T, strict=True):
            result[key + "_flagged"] = x
            result[key + "_unflagged"] = y
            result[key + "_gap"] = x - y
    return result


def forecast(dates, ok, event, ramp, scale, y, threshold, day0, extra):
    """Expanding logistic fits. At origin d the last available label is d-2."""
    n, m = event.shape
    actual = np.where(ok, event, np.nan)

    def rate(k):
        return past(actual, k).mean().to_numpy()

    base = rate(365)
    recent = rate(84)
    t = np.arange(n)
    day = dates.dayofweek.to_numpy()
    dow = np.eye(7)[day]
    weekly = np.stack([np.broadcast_to(z[:, None], (n, m)) for z in dow.T], -1)
    dayyear = dates.dayofyear.to_numpy() * 2 * np.pi / 365.25
    calendar = [weekly[:, :, i] for i in range(6)] + [
        np.tile(v[:, None], (1, m)) for v in (np.cos(dayyear), np.sin(dayyear))
    ]
    # Last available reading for the issue day is the one ending at 16:30.
    early = y[:, :, :33]
    obs = np.isfinite(early)
    mean = np.nansum(early, axis=-1) / np.maximum(1, obs.sum(-1))
    jump = np.max(np.nan_to_num(abs(np.diff(early, axis=-1))), axis=-1)
    trailing = np.where(ok, ramp, np.nan)

    def lag(x, k):
        return pd.DataFrame(x).shift(k).to_numpy()

    safe = np.where(scale > 0, scale, np.nan)
    more = [
        rate(7),
        rate(28),
        lag(actual, 2),
        lag(actual, 7),
        lag(mean, 1) / safe,
        lag(jump, 1) / safe,
        lag(early[:, :, -1], 1) / safe,
        past(trailing, 7).mean().to_numpy() / safe,
        past(trailing, 84).mean().to_numpy() / safe,
        threshold / safe,
    ]
    same = np.stack([lag(actual, k) for k in range(7, 169, 7)])
    conditional = (np.nansum(same, axis=0) + 14 * base) / (np.isfinite(same).sum(0) + 14)
    simple = [base, recent, conditional, *calendar]
    evalmask = ok & (t[:, None] >= day0)
    assert np.isfinite(base[evalmask]).all()
    pred = {
        "annual": base,
        "recent": np.where(np.isfinite(recent), recent, base),
        "weekday": conditional,
    }
    models = {"calendar": simple, "history": simple + more}
    if extra:
        # Keep threshold and completed-day history, remove the issue day's
        # first 33 readings to isolate their additional forecasting value.
        models["completed"] = simple + more[:4] + more[7:]
    for model, features in models.items():
        x = np.nan_to_num(np.stack(features, -1), nan=-1.0).clip(-1, 10)
        out = np.full((n, m), np.nan)
        for start in range(day0, n, 28):
            use = ok & (t[:, None] <= start - 2) & np.isfinite(base)
            test = evalmask & (t[:, None] >= start) & (t[:, None] < start + 28)
            assert np.where(use)[0].max() <= np.where(test)[0].min() - 2
            standard = StandardScaler().fit(x[use])
            fit = LogisticRegression(C=0.1, max_iter=300).fit(
                standard.transform(x[use]), event[use]
            )
            out[test] = fit.predict_proba(standard.transform(x[test]))[:, 1]
        pred[model] = out
    a, b = np.where(evalmask)
    obs = event[evalmask].astype(float)
    vals = {"event_rate": obs}
    for key, p in pred.items():
        prob = p[evalmask]
        assert np.isfinite(prob).all()
        vals[key + "_brier"] = (obs - prob) ** 2
        vals[key + "_bias"] = prob - obs
    return a, b, vals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min42", action="store_true")
    args = parser.parse_args()
    rows = []
    for source in ("sense", "uci"):
        dates, y, groups, active, first, flag = inputs(source)
        day0 = dates.get_loc(first)
        ok = np.stack([valid(y[:, j], active) for j in range(len(groups))], axis=1)
        # 42 interior transitions with room for an independent pre/post check.
        diff = abs(np.diff(y, axis=-1))
        slots = 3 + diff[:, :, 2:44].argmax(axis=-1)
        delta, step = dynamics(y, slots)
        ramp = abs(delta)
        lasting = (step >= 0.5 * ramp) & (ramp > 0)
        allmax = diff.max(-1)
        q = past(np.where(ok, ramp, np.nan), 84).quantile(0.9).to_numpy()
        scale = past(np.where(ok, y.mean(-1), np.nan), 84).mean().to_numpy()
        age = past(np.where(ok, 1.0, np.nan), 84).count().to_numpy()
        fallback = ~(age >= 42)
        if args.min42:
            ok &= (age >= 42) & np.isfinite(q) & (scale > 0)
        else:
            # At sparsely observed sites, use all complete earlier days.
            # Require 42 observations before using a day as a training example.
            archive = past(np.where(ok, ramp, np.nan), len(y))
            q = np.where(fallback, archive.quantile(0.9).to_numpy(), q)
            scale = np.where(
                fallback, past(np.where(ok, y.mean(-1), np.nan), len(y)).mean().to_numpy(), scale
            )
            enough = (archive.count().to_numpy() >= 42) & np.isfinite(q) & (scale > 0)
            assert enough[ok & (np.arange(len(y))[:, None] >= day0)].all()
            ok &= enough
        later = np.arange(len(y))[:, None] >= day0
        print(
            source,
            "valid days",
            np.sum(ok & later),
            "initial",
            np.sum(later & np.stack([valid(y[:, j], active) for j in range(len(groups))], axis=1)),
            flush=True,
        )
        for cutoff, threshold in (("rolling_q90", q), ("half_mean", 0.5 * scale)):
            large = ramp > threshold

            def emit(
                task,
                a,
                b,
                vals,
                by_chp=False,
                *,
                groups=groups,
                day0=day0,
                flag=flag,
                source=source,
                cutoff=cutoff,
            ):
                out = aggregate(a, b, groups, day0, vals, flag if by_chp else None)
                if task.startswith("forecast"):
                    for ref in ("annual", "recent", "weekday", "calendar", "completed"):
                        if ref + "_brier" not in out:
                            continue
                        out["history_skill_vs_" + ref] = (
                            1 - out["history_brier"] / out[ref + "_brier"]
                        )
                for key, v in out.items():
                    lo, hi = np.percentile(v[1:], [2.5, 97.5])
                    rows.append(
                        dict(
                            source=source,
                            threshold=cutoff,
                            task=task,
                            metric=key,
                            cases=len(a),
                            series=len(np.unique(b)),
                            clusters=len(np.unique(groups[b])),
                            estimate=v[0],
                            lower=lo,
                            upper=hi,
                        )
                    )

            keep = ok & later
            a, b = np.where(keep)
            vals = dict(
                large=large[keep],
                persistent_large=(large & lasting)[keep],
                interior_captures_max=(ramp == allmax)[keep],
            )
            if not args.min42:
                vals["fallback"] = fallback[keep]
            emit("rates", a, b, vals)
            if flag is not None:
                emit("chp_rates", a, b, vals, True)
            a, b = np.where(keep & large)
            emit("events", a, b, dict(lasting=lasting[a, b], up=delta[a, b] > 0))
            for same in (False, True):
                a, b, vals = match(y, ok, large, slots, delta, step, day0, same)
                if len(a):
                    if not args.min42:
                        vals["common_cutoff_difference"] = (
                            vals["lasting"].astype(float) - vals["control_at_event_cutoff"]
                        )
                    emit("match_max" if same else "match", a, b, vals)
            for name, event in (("large", large), ("persistent", large & lasting)):
                a, b, vals = forecast(
                    dates, ok, event, ramp, scale, y, threshold, day0, extra=not args.min42
                )
                emit("forecast_" + name, a, b, vals)
        OUT.mkdir(exist_ok=True, parents=True)
        df = pd.DataFrame(rows)
        df.to_csv(
            OUT / ("switches_min42.csv" if args.min42 else "switches.csv"),
            index=False,
            float_format="%.10g",
        )
        print(
            df[
                (df.source == source)
                & (
                    df.metric.isin(
                        [
                            "large",
                            "persistent_large",
                            "lasting",
                            "difference",
                            "lasting_after_subtraction",
                            "persistent_large_gap",
                            "history_skill_vs_calendar",
                        ]
                    )
                )
            ]
            .round(4)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
