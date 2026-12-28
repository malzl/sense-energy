"""Demand on the hottest days of summer 2026, predicted before the meter readings exist.

Realised weather of 2026 (ERA5) on the real calendar of 2026. The predicted number is the contrast of
counterfactual.py: hottest 5% of days of each site minus its other days of the same month and type of day.
    python summer_2026.py tests     shape of the reaction and change between summers
    python summer_2026.py           prediction by group and estimator, with intervals
"""

import sys

import numpy as np
import pandas as pd
from counterfactual import contrast, convex, table
from events import at_sites, read
from response import ci, fit, within
from scenario_base import FOUR, HOME, PRIVATE, four, panel
from scipy.stats import t as student

BANK = pd.to_datetime(["2026-05-04", "2026-05-25", "2026-08-31"])
GROUPS = FOUR + ["All without acute CHP"]


def summer(a):
    """The table of counterfactual.py for 1 June to 31 August 2026 without readings."""
    parts = [[at_sites(a, x) for x in read(2026, m)] for m in (5, 6, 7, 8)]
    ix = pd.DatetimeIndex(np.concatenate([p[0][0] for p in parts]))
    t, s = (np.concatenate([p[k][1] for p in parts]) for k in (0, 1))
    assert (np.diff(ix.asi8) == np.diff(ix.asi8)[0]).all()
    day = pd.date_range("2026-06-01", "2026-08-31")
    at = np.array([ix.get_loc(x - pd.Timedelta(hours=1)) for x in day])[:, None] + np.arange(
        24
    )  # summer time
    T, S = t[at].mean(1), s[at].mean(1)
    L = np.mean([t[at - 24 * k].mean(1) for k in (1, 2, 3)], 0)
    col = lambda v: np.repeat(np.asarray(v)[:, None], 77, 1)  # noqa: E731
    d = dict(
        T=T,
        L=L,
        S=S,
        use=col(~day.isin(BANK)),
        kind=col(np.maximum(day.weekday - 4, 0)),
        month=col(day.month),
        year=col(day.year),
        doy=col(day.dayofyear),
        t=col(np.arange(len(day))),
    )
    d["site"] = np.repeat(np.arange(77)[None], len(day), 0)
    d["cell"] = d["site"] * 10_000_000 + d["year"] * 1000 + d["month"] * 10 + d["kind"]
    return day, d


def tests(a, grp, d, valid):
    warm = valid & np.isin(d["month"], (5, 6, 7, 8, 9))
    for g, name in enumerate(GROUPS):
        sel = (grp == g) if g < 4 else (grp != 1)
        ok = warm & sel[None]
        c = pd.factorize(d["cell"][ok])[0]
        X, y = convex(d["T"][ok]), d["y"][ok].astype(float)[:, None]
        b, B = fit(within(X, c), within(y, c), d["block"][ok], 2000)
        gap = B[:, 3, 0] - B[:, 2, 0]
        year = d["year"][ok] - 2024
        for lab, Z in (
            ("one slope", np.maximum(d["T"][ok] - 16, 0)[:, None]),
            ("two slopes", X[:, 2:]),
        ):
            Q = np.concatenate([X, Z * year[:, None]], 1)
            q, R = fit(within(Q, c), within(y, c), d["block"][ok], 2000)
            print(
                f"{name}: change per year of the slope, {lab}:",
                "; ".join(
                    f"{q[k, 0]:+.2f} [{ci(R[:, k, 0])[0]:+.2f}, {ci(R[:, k, 0])[1]:+.2f}]"
                    for k in range(4, Q.shape[1])
                ),
            )
        print(
            f"{name}: 16-20 {b[2, 0]:+.2f} [{ci(B[:, 2, 0])[0]:+.2f}, {ci(B[:, 2, 0])[1]:+.2f}], above 20 {b[3, 0]:+.2f} [{ci(B[:, 3, 0])[0]:+.2f}, {ci(B[:, 3, 0])[1]:+.2f}], difference {b[3, 0] - b[2, 0]:+.2f} [{ci(gap)[0]:+.2f}, {ci(gap)[1]:+.2f}]"
        )


def draw(X, Y, block, strata, draws=2000):
    """Least squares; fortnights are resampled within strata, so that every draw holds warm fortnights."""
    ids, inv = np.unique(block, return_inverse=True)
    A = np.zeros((len(ids), X.shape[1], X.shape[1]))
    C = np.zeros((len(ids), X.shape[1]))
    for k in range(len(ids)):
        i = inv == k
        A[k], C[k] = X[i].T @ X[i], X[i].T @ Y[i]
    s = np.zeros(len(ids), int)
    np.maximum.at(s, inv, strata)
    rng = np.random.default_rng(7)
    w = np.zeros((draws + 1, len(ids)))
    w[0] = 1
    for v in np.unique(s):
        j = np.flatnonzero(s == v)
        w[1:, j] = rng.multinomial(len(j), np.ones(len(j)) / len(j), draws)
    return np.linalg.solve(np.tensordot(w, A, 1), np.tensordot(w, C, 1)[..., None])[..., 0]


def main():
    a = panel()
    grp = four(a)
    _, d = table(a)
    valid = (
        d["use"]
        & np.isfinite(d["T"])
        & np.isfinite(d["L"])
        & np.isfinite(d["S"])
        & np.isfinite(d["y"])
    )
    if "tests" in sys.argv:
        return tests(a, grp, d, valid)
    day, n = summer(a)
    limit = np.nanmax(np.where(valid, d["T"], np.nan), 0)
    print(
        "summer 2026: mean",
        n["T"].mean().round(2),
        "95th percentile",
        np.quantile(n["T"], 0.95).round(1),
        "maximum",
        n["T"].max().round(1),
        "earlier maximum of a site, median",
        np.median(limit).round(1),
    )
    X = convex(d["T"])
    warm = np.isin(d["month"], (5, 6, 7, 8, 9))
    at, v = contrast(n, dict(T=n["T"]), n["use"], "summer", 2026)
    print(
        "hottest days: mean temperature",
        n["T"][at[:, 0], at[:, 1]].mean().round(1),
        "above the other days by",
        v["T"].mean().round(1),
        "share above the earlier maximum of the site",
        (n["T"][at[:, 0], at[:, 1]] > limit[at[:, 1]]).mean().round(2),
    )
    print("dates", [str(day[k].date()) for k in np.unique(at[:, 0])])
    rows = []
    for outcome in ("y", "peak"):
        for label, years, cap in [
            ("continues", (2023, 2024, 2025), False),
            ("flat above the earlier maximum", (2023, 2024, 2025), True),
            ("as in summer 2025", (2025,), False),
        ]:
            train = valid & (np.isin(d["year"], years) | ~warm)
            t = np.minimum(n["T"], limit) if cap else n["T"]
            f = convex(t)
            _, c = contrast(n, {str(k): f[..., k] for k in range(4)}, n["use"], "summer", 2026)
            sg = grp[at[:, 1]]
            part, size = {}, {}
            for q in range(4):
                ok = train & (grp == q)[None]
                code = pd.factorize(d["cell"][ok])[0]
                z = draw(
                    within(X[ok].astype(float), code),
                    within(d[outcome][ok].astype(float), code),
                    d["block"][ok],
                    warm[ok].astype(int),
                )
                i = sg == q
                part[q], size[q] = z @ np.array([c[str(k)][i].sum() for k in range(4)]), i.sum()
            for g, name in enumerate(GROUPS):
                use = [g] if g < 4 else [0, 2, 3]
                z = sum(part[q] for q in use) / sum(size[q] for q in use)
                rows.append((outcome, label, name, z[0], *ci(z[1:]), sum(size[q] for q in use)))
    t = pd.DataFrame(
        rows, columns=["outcome", "reaction", "group", "contrast", "lo", "hi", "site_days"]
    )
    # Summers differ from each other. The errors of the three hidden summers (rehearsal, all other data used), scaled by
    # the size of the predicted contrast, are added to the interval (Student's t with 3 degrees of freedom).
    r = pd.read_csv(HOME / "rehearsal.csv").query(
        "season == 'summer' and scheme == 'left out' and estimator == 'regression, day only'"
    )
    miss = (r.measured - r.predicted).pow(2).groupby([r.outcome, r.group]).mean().pow(0.5)
    size = r.groupby(["outcome", "group"]).predicted.mean()
    k = pd.MultiIndex.from_frame(t[["outcome", "group"]])
    t["miss"] = miss.reindex(k).to_numpy() * t.contrast.to_numpy() / size.reindex(k).to_numpy()
    half = student.ppf(0.975, 3) * np.hypot(t.miss, (t.hi - t.lo) / 3.92)
    t["wide_lo"], t["wide_hi"] = t.contrast - half, t.contrast + half
    print(r[["outcome", "year", "group", "measured", "predicted"]].round(1).to_string(index=False))
    print(t.round(1).to_string())
    t.to_csv(HOME / "summer_2026_draft.csv", index=False)
    assert PRIVATE


if __name__ == "__main__":
    main()
