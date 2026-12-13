"""Sharp paired CRPS bounds for missing outcomes on the fixed v2 forecast panel.

Run .venv/bin/python -B results/papers/clinical_forecasting/robustness/bounds/compute_bounds.py.
The only write is an aggregate CSV beside this script. No forecasting is rerun.
"""

import os
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
ROOT = PAPER.parents[2]
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import LEVELS, OUT  # noqa: E402
from score import crps13  # noqa: E402

NO = "large_c32768_none"
CAL = "large_c32768_flag"
TEMP = "large_c32768_temp"
TYP = "large_c32768_tempclim"
TREE = "lgb_long"
TREE_REFIT = "lgb_long_refit"
TREE_TEMP = "lgb_long_temp"
TREE_TYP = "lgb_long_tempclim"
BLOCK = 65536


def cdf(q, z, right):
    """CDF limits at z for linearly connected quantiles, including atoms at tied knots."""
    i = np.zeros_like(z, dtype=np.int16)
    for k in range(len(LEVELS)):
        i += (q[:, k, None] <= z) if right else (q[:, k, None] < z)
    low = np.clip(i - 1, 0, len(LEVELS) - 2)
    x0 = np.take_along_axis(q, low, axis=1)
    x1 = np.take_along_axis(q, low + 1, axis=1)
    u = LEVELS[low] + (LEVELS[low + 1] - LEVELS[low]) * (z - x0) / np.where(x1 > x0, x1 - x0, 1)
    return np.where(i == 0, 0, np.where(i == len(LEVELS), 1, u))


def extrema(a, b):
    """Exact lower and upper CRPS(a,y)-CRPS(b,y) on y >= 0, paired row by row."""
    knots = np.sort(np.column_stack([np.zeros(len(a)), a, b]), axis=1)
    left, right = knots[:, :-1], knots[:, 1:]
    width = right - left
    # On a positive-width interval the derivative is twice an affine CDF difference.
    d0 = cdf(a, left, True) - cdf(b, left, True)
    d1 = cdf(a, right, False) - cdf(b, right, False)
    zero = crps13(knots[:, 0], a) - crps13(knots[:, 0], b)
    at_knots = zero[:, None] + np.cumsum(
        np.column_stack([np.zeros(len(a)), width * (d0 + d1)]), axis=1
    )
    # t is the fraction of this interval up to an interior zero of the derivative.
    t = np.divide(d0, d0 - d1, out=np.zeros_like(d0), where=(width > 0) & (d0 * d1 < 0))
    inner = left + width * t
    values = np.column_stack([at_knots, at_knots[:, :-1] + width * t * d0])
    candidates = np.column_stack([knots, inner])
    ix = np.arange(len(a))
    lo, hi = values.min(1), values.max(1)
    # Check every attained bound against the archived scorer. Beyond both supports
    # the score difference is constant because both scores have the same slope.
    for arg, expected in [(values.argmin(1), lo), (values.argmax(1), hi)]:
        y = candidates[ix, arg]
        assert (y >= 0).all()
        np.testing.assert_allclose(crps13(y, a) - crps13(y, b), expected, rtol=1e-10, atol=2e-8)
    return lo, hi


def check_extrema():
    """Deterministic point masses, ties, crossing CDFs, swapped order and grid bracketing."""
    u = np.random.default_rng(413)
    a, b = (np.sort(u.integers(0, 51, size=(96, 13)).astype(float), axis=1) for _ in range(2))
    a[0], b[0] = 4.0, 10.0
    a[1] = b[1]
    a[2], b[2] = 0.0, 15.0
    lo, hi = extrema(a, b)
    np.testing.assert_allclose(lo[:3], [-6, 0, -15], atol=1e-9)
    np.testing.assert_allclose(hi[:3], [6, 0, 15], atol=1e-9)
    l2, h2 = extrema(b, a)
    np.testing.assert_allclose(lo, -h2, atol=1e-9)
    np.testing.assert_allclose(hi, -l2, atol=1e-9)
    grid = np.linspace(0, 55, 1101)
    aa, bb = (np.repeat(q, len(grid), axis=0) for q in (a, b))
    y = np.tile(grid, len(a))
    values = (crps13(y, aa) - crps13(y, bb)).reshape(len(a), -1)
    assert np.all(lo <= values.min(1) + 1e-8) and np.all(hi >= values.max(1) - 1e-8)
    # Every grid knot here is integer. A strict improvement over the grid needs an interior root.
    assert np.any(lo < values.min(1) - 1e-7) or np.any(hi > values.max(1) + 1e-7)
    assert np.max(values.min(1) - lo) < 0.051 and np.max(hi - values.max(1)) < 0.051


def subset_cases(name, lead):
    if name == "test":
        c = pd.read_parquet(OUT / f"cases/d{lead:02d}.parquet")
        return c[c.split.eq("test") & c.eligible].reset_index(drop=True), f"d{lead:02d}"
    c = pd.read_parquet(OUT / f"inputs/{name}.parquet")
    assert c.lead.eq(lead).all()
    if "eligible" in c:
        assert c.eligible.all()
    return c, f"{name}_d{lead:02d}"


def reduced_losses(file, case_rows, truth, missing):
    """Retain one observed sum per eligible site-day and the missing-slot quantiles."""
    q = np.load(file, mmap_mode="r")
    assert q.shape == (len(case_rows), 48, 13)
    raw = q.reshape(-1, 13)
    target = truth.ravel()
    row_ix = (np.flatnonzero(case_rows)[:, None] * 48 + np.arange(48)).ravel()
    keep = np.flatnonzero(~missing.ravel())
    cost = np.zeros_like(target)
    for start in range(0, len(keep), BLOCK):
        i = keep[start : start + BLOCK]
        z = raw[row_ix[i]].astype(float)
        assert np.isfinite(z).all() and (np.diff(z, axis=1) >= 0).all()
        cost[i] = crps13(target[i], z)
    holes = raw[row_ix[missing.ravel()]].astype(float)
    assert np.isfinite(holes).all() and (np.diff(holes, axis=1) >= 0).all()
    assert (holes >= 0).all()
    return cost.reshape(-1, 48).sum(axis=1), holes


def summary(c, obs, lo, hi, scale, by_date):
    """The two target weights are equal sites or equal dates with equal sites within date."""
    n = c.observed.to_numpy()
    j = c.j.to_numpy()
    assert np.array_equal(np.unique(j), np.arange(len(scale)))
    assert (np.bincount(j, n) > 0).all()
    v = 100 / scale[j]
    if by_date:
        g = pd.factorize(c.day)[0]
        w = np.bincount(g, (n > 0).astype(float))
        assert (w > 0).all()
        orig = np.bincount(g, obs * v / np.maximum(n, 1)) / w
        den = np.bincount(g) * 48
    else:
        g = j
        orig = np.bincount(g, obs * v) / np.bincount(g, n)
        den = np.bincount(g) * 48
    lower = np.bincount(g, (obs + lo) * v) / den
    upper = np.bincount(g, (obs + hi) * v) / den
    assert (lower <= upper + 1e-10).all()
    return dict(
        weight="date" if by_date else "site",
        sites=c.j.nunique(),
        dates=c.day.nunique(),
        eligible_days=len(c),
        observed_days=(n > 0).sum(),
        empty_days=(n == 0).sum(),
        partial_days=((n > 0) & (n < 48)).sum(),
        potential_slots=len(c) * 48,
        observed_slots=n.sum(),
        missing_slots=len(c) * 48 - n.sum(),
        observed_change=orig.mean(),
        change_lower=lower.mean(),
        change_upper=upper.mean(),
        improvement_lower=-upper.mean(),
        improvement_upper=-lower.mean(),
        units_observed_better=(orig < 0).sum(),
        units_guaranteed_better=(upper < 0).sum(),
        units_possibly_better=(lower < 0).sum(),
    )


def run(panel, roster, name, h, pairs):
    c, folder = subset_cases(name, h)
    assert np.array_equal(roster.site.to_numpy()[c.j], c.site)
    use = ~c.clock_change.to_numpy()
    if name == "events":
        use &= c.group.eq("holiday").to_numpy()
    c = c[use].reset_index(drop=True)
    assert not c.duplicated(["day", "j"]).any()
    rows = c["first"].to_numpy()[:, None] + np.arange(48)
    y = panel[rows, c.j.to_numpy()[:, None]].astype("float64")
    missing = ~np.isfinite(y)
    assert (y[~missing] >= 0).all()
    assert np.array_equal(c.observed, (~missing).sum(1))
    miss_case = np.nonzero(missing)[0]
    scale = roster.scale_kwh.to_numpy()
    contrasts = []
    model_scores = {}
    for a, b in pairs:
        for key in (a, b):
            if key not in model_scores:
                file = OUT / "forecasts" / folder / f"{key}.npy"
                model_scores[key] = reduced_losses(file, use, y, missing)
        x, qa = model_scores[a]
        z, qb = model_scores[b]
        lower, upper = extrema(qa, qb)
        lo = np.bincount(miss_case, lower, minlength=len(c))
        hi = np.bincount(miss_case, upper, minlength=len(c))
        all_cases = np.ones(len(c), dtype=bool)
        masks = [("all", all_cases, False)]
        if name == "events":
            masks = [
                (tag, c.split.eq(split).to_numpy(), bydate)
                for tag, split in [("earlier", "confirm"), ("later", "dev")]
                for bydate in (True, False)
            ]
        elif (a, b) == (CAL, NO):
            hol = c.holiday.to_numpy()
            masks.extend(
                [("ordinary", ~hol, False), ("holiday", hol, True), ("holiday", hol, False)]
            )
            if h == 1:
                with np.load(OUT / "panel.npz") as file:
                    issue_holiday = file["holiday"][c["last"].to_numpy()] > 0
                masks.append(("ordinary_excluding_holiday_issue", ~hol & ~issue_holiday, False))
        for subgroup, sel, bydate in masks:
            row = summary(c[sel], (x - z)[sel], lo[sel], hi[sel], scale, bydate)
            contrasts.append(dict(panel=name, lead=h, subset=subgroup, model=a, reference=b, **row))
        print(
            name,
            h,
            a,
            b,
            contrasts[-len(masks)]["observed_change"],
            contrasts[-len(masks)]["change_lower"],
            contrasts[-len(masks)]["change_upper"],
            flush=True,
        )
    return contrasts


def check_paper(df):
    # Reconciliation with published precision. Forecast archives remain read-only.
    benchmark = pd.read_csv(PAPER / "analysis/pairs.csv")
    temperature = pd.read_csv(PAPER / "analysis/temperature_pairs.csv")
    holiday = pd.read_csv(PAPER / "calendar/calendar_contrasts.csv")
    ordinary = pd.read_csv(PAPER / "calendar/calendar_everyday.csv")
    for row in df.itertuples():
        if row.panel == "test" and row.subset == "all":
            f = benchmark[
                (benchmark.lead == row.lead)
                & (benchmark.model == row.model)
                & (benchmark.rival == row.reference)
            ]
            if f.empty and row.lead == 1:
                f = temperature[
                    (temperature.period == "test")
                    & (temperature.model == row.model)
                    & (temperature.reference == row.reference)
                ]
        elif row.panel == "events" and row.weight == "date":
            f = holiday[(holiday.period == row.subset) & (holiday.group == "holiday")]
        elif row.panel == "test" and row.lead == 1 and row.subset.startswith("ordinary"):
            f = ordinary[(ordinary.group == row.subset) & (ordinary.method == "calendar")]
        else:
            continue
        if len(f):
            assert abs(f.change.item() - row.observed_change) < 1e-7


def main():
    check_extrema()
    with np.load(OUT / "panel.npz") as a:
        panel = a["y"]
    roster = pd.read_csv(OUT / "roster.csv").sort_values("j")
    assert np.array_equal(roster.j, np.arange(77)) and (roster.scale_kwh > 0).all()
    rows = run(panel, roster, "events", 1, [(CAL, NO)])
    for h in (1, 2, 7, 14):
        pairs = [(NO, TREE_REFIT), (CAL, NO)]
        if h == 1:
            pairs += [
                (TEMP, CAL),
                (TEMP, TYP),
                (TREE_TEMP, TREE),
                (TREE_TEMP, TREE_TYP),
                (TEMP, TREE_TEMP),
                (NO, TREE),
                (NO, "base_c32768_none"),
            ]
        rows += run(panel, roster, "test", h, pairs)
    rows += run(panel, roster, "confirm", 1, [(TEMP, CAL), (TEMP, TYP)])
    df = pd.DataFrame(rows)
    check_paper(df)
    test = df[df.panel.eq("test") & df.lead.eq(1)]
    assert (test[test.subset.eq("all")].missing_slots == 11832).all()
    # The independent event and routine forecast archives cover the same seven test holidays.
    for w in ("site", "date"):
        routine = test[test.subset.eq("holiday") & test.weight.eq(w)]
        event = df[df.panel.eq("events") & df.subset.eq("later") & df.weight.eq(w)]
        for field in ("observed_change", "change_lower", "change_upper"):
            assert abs(routine[field].item() - event[field].item()) < 1e-7
    df.to_csv(HERE / "bounds.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
