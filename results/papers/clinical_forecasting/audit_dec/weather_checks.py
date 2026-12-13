"""Reanalyse archived one-day forecasts. All exports are aggregate, no site identifiers."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

B = Path(__file__).resolve().parent
ROOT = B.parents[3]
D = ROOT / "results/experiments/hospital_forecast_v2"
sys.path.insert(0, str(ROOT / "code/scripts/hospital_forecast_v2"))
from common import load_panel  # noqa: E402
from score import Panel, crps13, test_cases  # noqa: E402

a, r = load_panel()
sites = len(r)
assert sites == 77 and np.array_equal(r.j, np.arange(sites))
chp = r.chp.to_numpy()
units = (
    pd.read_parquet(ROOT / "code/data/interim/eric_2023_24_site.parquet")
    .drop_duplicates("site_code")
    .set_index("site_code")
    .chp_units.reindex(r.site)
)
zero = units.eq(0).to_numpy()
assert np.array_equal(units.gt(0).to_numpy(), chp) and zero.sum() == 46
trust = pd.factorize(r.trust)[0]
days = pd.DatetimeIndex(a["day"][::48])
holiday = a["holiday"][::48].astype(bool)
clock = a["clock_change"][::48].astype(bool)
scale = r.scale_kwh.to_numpy()
obs = a["y"].reshape(len(days), 48, sites).transpose(0, 2, 1).astype(float)
event = pd.read_csv(
    ROOT / "code/reports/temperature_response_forecast/real_event_site_day_attribution.csv",
    parse_dates=["local_date"],
)
events = {k: v.local_date.unique() for k, v in event.groupby("event_type")}
srows, rr, method = [], [], []
counts = {}

draws = 3999
records = {}
by_block = {}
therm = (
    np.load(D / "inputs/temperature_test_d01.npz")["past"]
    .reshape(len(days), 48, sites)
    .mean(1, dtype=float)
)


def site(v, j, n):
    total = np.bincount(j, weights=v, minlength=sites)
    den = np.bincount(j, weights=n, minlength=sites)
    return np.divide(total, den, out=np.full(sites, np.nan), where=den > 0)


def spell(x):
    # Assign all days of runs of at least three, bounded by the sample.
    x = np.pad(x, ((2, 2), (0, 0)))
    triples = x[:-2] & x[1:-1] & x[2:]
    return triples[:-2] | triples[1:-1] | triples[2:]


def paired(k, keep):
    idx = keep & (n > 0)
    if not idx.any():
        return
    js, ds, ns = j[idx], d[idx], n[idx]
    used = np.unique(js)
    block = (ds - start) // 14
    bmax = (end - start + 13) // 14

    def cell(vals):
        return np.bincount(block * sites + js, weights=vals, minlength=bmax * sites).reshape(
            bmax, sites
        )[:, used]

    den = cell(ns)
    weights = np.random.default_rng(413).multinomial(bmax, np.full(bmax, 1 / bmax), draws)
    keep_boot = (weights @ den > 0).all(1)
    wpos = np.random.default_rng(413).exponential(size=(draws, bmax))
    base = dict(
        period=period,
        group=k,
        sites=len(used),
        dates=len(np.unique(ds)),
        site_days=len(ds),
        slots=ns.sum(),
        blocks=int((den.sum(1) > 0).sum()),
    )
    for ref in ("calendar", "typical"):
        z = cell((scores[ref] - scores["issued"])[idx])
        bysite = z.sum(0) / den.sum(0)
        dif = bysite.mean()
        estimates = wpos @ z / (wpos @ den)
        lo, hi = np.quantile(estimates.mean(1), [0.025, 0.975])
        low, high = np.nan, np.nan
        if keep_boot.any():
            wb = weights[keep_boot]
            low, high = np.quantile((wb @ z / (wb @ den)).mean(1), [0.025, 0.975])
        levels = [(cell(scores[u][idx]).sum(0) / den.sum(0)).mean() for u in (ref, "issued")]
        assert abs(levels[0] - levels[1] - dif) < 1e-8
        omit = []
        for i in np.flatnonzero(den.sum(1) > 0):
            delta = den.sum(0) - den[i]
            if (delta > 0).any():
                omit.append(((z.sum(0) - z[i])[delta > 0] / delta[delta > 0]).mean())
        srows.append(
            dict(
                **base,
                reference=ref,
                ref_crps=levels[0],
                issued_crps=levels[1],
                gain=dif,
                lo=low,
                hi=high,
                valid_boot=keep_boot.sum(),
                positive_weight_lo=lo,
                positive_weight_hi=hi,
                sites_better=(bysite > 0).sum(),
                min_omit_block=min(omit, default=np.nan),
                max_omit_block=max(omit, default=np.nan),
            )
        )
        if k == "all":
            chk = p.paired(raw[ref], raw["issued"])
            np.testing.assert_allclose(
                [dif, low, high], [chk[x] for x in ("change", "lo", "hi")], atol=1e-8
            )
        records[(period, k, ref)] = site((scores[ref] - scores["issued"])[idx], js, ns)
        baseline = site(scores[ref][idx], js, ns)
        records[(period, k, ref + "_baseline")] = baseline
        records[(period, k, ref + "_relative")] = 100 * records[period, k, ref] / baseline
        if ref == "calendar" and k in (
            "all",
            "cold",
            "hot",
            "LightGBM_all",
            "LightGBM_cold",
            "LightGBM_hot",
        ):
            # Number of observations per site and 14-day block, no materialised predictions.
            by_block[period, k] = (den, z, cell(scores[ref][idx]))


def matched(kind, mask, middle):
    # Same weekday within 28 days on both sides. One pair for each observed extreme.
    full = np.zeros_like(mask)
    full[d, j] = n == 48
    full &= ~holiday[:, None]
    target, js = np.nonzero(mask & full)
    moderate = middle & full
    t = np.arange(7, 29, 7)
    before = target[:, None] - t
    after = target[:, None] + t
    left = np.max(np.where(moderate[before, js[:, None]], before, -1), axis=1)
    right = np.min(
        np.where((after < end) & moderate[after.clip(max=len(days) - 1), js[:, None]], after, end),
        axis=1,
    )
    use = (left >= start) & (right < end)
    target, js, left, right = [u[use] for u in [target, js, left, right]]
    assert (days[left].weekday == days[target].weekday).all() and (
        days[right].weekday == days[target].weekday
    ).all()
    w = (right - target) / (right - left)
    daily = obs.sum(-1)
    y = daily[target, js]
    base = w * daily[left, js] + (1 - w) * daily[right, js]
    counts[(period, kind)] = np.bincount(js, minlength=sites)

    def mean(x):
        return site(x, js, np.ones_like(js))

    observed = 100 * (mean(y) / mean(base) - 1)
    records[period, kind, "response"] = observed
    keep = np.zeros_like(mask)
    keep[target, js] = True
    paired(kind + "_matched", keep[d, j])
    # Compute error in the daily total of forecast medians, with identical matched controls.
    # This is a residual diagnostic, not a quantile forecast of the daily total.
    for model in ("calendar", "typical", "issued"):
        total = med[model]
        pred = total[target, js]
        ref = w * total[left, js] + (1 - w) * total[right, js]
        gap = 100 * mean((y - base) - (pred - ref)) / mean(base)
        assert np.isfinite(gap).sum() == np.isfinite(observed).sum()
        method.append(
            dict(
                period=period,
                condition=kind,
                model=model,
                sites=np.isfinite(observed).sum(),
                dates=len(np.unique(target)),
                site_days=len(js),
                median_import_difference=np.nanmedian(observed),
                median_unexplained_difference=np.nanmedian(gap),
                sites_positive_residual=np.sum(gap > 0),
            )
        )


def rank_check(label, x, y, keep):
    have = np.isfinite(x) & np.isfinite(y) & keep
    ids = trust[have]
    x = x[have]
    y = y[have]
    blocks = np.unique(ids)
    groups = [np.flatnonzero(ids == v) for v in blocks]

    def corr(v1, v2):
        u = rankdata(v1, axis=-1)
        v = rankdata(v2, axis=-1)
        u -= u.mean(-1, keepdims=True)
        v -= v.mean(-1, keepdims=True)
        return (u * v).sum(-1) / np.sqrt((u * u).sum(-1) * (v * v).sum(-1))

    # Resample whole trusts, preserve the paired site measurements from the two years.
    rep = np.random.default_rng(413).integers(len(groups), size=(draws, len(groups)))
    lookup = {}
    for z in rep:
        ii = np.concatenate([groups[g] for g in z])
        lookup.setdefault(len(ii), []).append(ii)
    boot = np.concatenate([corr(x[np.array(ii)], y[np.array(ii)]) for ii in lookup.values()])
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    leave = [corr(x[ids != g], y[ids != g]) for g in blocks]
    m = int(np.ceil(len(x) / 5))
    order = np.argsort(x)
    higher = order[-m:]
    best = np.argsort(y)[-m:]
    rr.append(
        dict(
            contrast=label,
            sites=len(x),
            trusts=len(blocks),
            rho=spearmanr(x, y).statistic,
            lo=lo,
            hi=hi,
            min_without_one_trust=min(leave),
            max_without_one_trust=max(leave),
            fifth_size=m,
            top_overlap=len(np.intersect1d(higher, best)),
            top_mean=np.mean(y[higher]),
            bottom_mean=np.mean(y[order[:m]]),
            all_mean=y.mean(),
        )
    )


for period, first, last in [
    ("earlier", "2024-06-01", "2025-06-01"),
    ("later", "2025-06-01", "2026-05-09"),
]:
    start = days.get_loc(first)
    end = days.searchsorted(last)
    cases = pd.read_parquet(D / "inputs/confirm.parquet") if period == "earlier" else test_cases(1)
    path = D / "forecasts" / ("confirm_d01" if period == "earlier" else "d01")
    p = Panel(cases, a, r)
    d = cases["first"].to_numpy() // 48
    j = cases.j.to_numpy()
    flag = cases.clock_change.to_numpy()
    assert (days[d] == cases.day).all() and np.array_equal(clock[d], flag)
    assert d.min() == start and d.max() == end - 1
    n = p.mask.sum(1)
    file = "confirm" if period == "earlier" else "test"
    with np.load(D / f"inputs/temperature_{file}_d01.npz") as data:
        assert (
            data["complete"].all()
            and np.array_equal(data["j"], j)
            and np.array_equal(data["day"], cases.day)
        )
        np.testing.assert_allclose(data["issued_mean"], therm[d, j], atol=2e-5)
    scores = {}
    raw = {}
    med = {}
    for tag, suffix in [("calendar", "flag"), ("typical", "tempclim"), ("issued", "temp")]:
        q = np.load(path / f"large_c32768_{suffix}.npy", mmap_mode="r")
        assert (
            q.shape == (len(cases), 48, 13)
            and np.isfinite(q).all()
            and np.min(np.diff(q, axis=2)) >= -1.0e-6
        )
        raw[tag] = crps13(p.y, q[p.mask])
        scores[tag] = 100 * np.bincount(p.case, weights=raw[tag], minlength=len(cases)) / scale[j]
        med[tag] = np.full((len(days), sites), np.nan)
        med[tag][d, j] = q[:, :, 6].sum(1, dtype=float)
    all_rows = np.ones(len(cases), bool)
    paired("all", all_rows)
    paired("no_recorded_CHP", ~chp[j])
    paired("reported_zero_CHP", zero[j])
    paired("reported_CHP", chp[j])
    if period == "later":
        paired("without_January_2", days[d] != pd.Timestamp("2026-01-02"))
        paired("without_all_18_dates", ~days[d].isin(event.local_date.unique()))
    paired("without_holidays_or_next_day", ~holiday[d] & ~holiday[d - 1])
    if period == "later":
        for name, ev in events.items():
            paired("selected_" + name, days[d].isin(ev))
            paired("without_selected_" + name, ~days[d].isin(ev))
    base = (days >= "2023-06-01") & (days < first) & ~clock
    lo, hi = np.quantile(therm[base], [0.1, 0.9], axis=0)
    this = ((days >= first) & (days < last) & ~clock)[:, None]
    cold = this & (therm < lo)
    hot = this & (therm > hi)
    middle = this & ~(cold | hot)
    paired("middle", middle[d, j])
    for name, tail in [("cold", cold), ("hot", hot)]:
        paired(name, tail[d, j])
        paired(name + "_spell", spell(tail)[d, j])
        paired(
            name + "_spell_no_holiday_or_next", spell(tail)[d, j] & ~holiday[d] & ~holiday[d - 1]
        )
        matched(name, tail, middle)
    print(period, "scored", len(p.y), flush=True)
    if period == "later":
        # Identical local-day calendar, training scales and observations. Fixed-parameter fit.
        for tag, suffix in [("calendar", ""), ("typical", "_tempclim"), ("issued", "_temp")]:
            q = np.load(path / f"lgb_long{suffix}.npy", mmap_mode="r")
            assert (
                q.shape == (len(cases), 48, 13)
                and np.isfinite(q).all()
                and np.min(np.diff(q, axis=2)) >= -1.0e-6
            )
            raw[tag] = crps13(p.y, q[p.mask])
            scores[tag] = (
                100 * np.bincount(p.case, weights=raw[tag], minlength=len(cases)) / scale[j]
            )
        for label, use in [("all", all_rows), ("cold", cold[d, j]), ("hot", hot[d, j])]:
            paired("LightGBM_" + label, use)

for sample, ok in [
    ("all", np.ones(sites, bool)),
    ("no_recorded_CHP", ~chp),
    ("reported_zero_CHP", zero),
]:
    rank_check(
        f"{sample}: overall gain vs calendar in both years",
        records["earlier", "all", "calendar"],
        records["later", "all", "calendar"],
        ok,
    )
    rank_check(
        f"{sample}: relative gain vs calendar in both years",
        records["earlier", "all", "calendar_relative"],
        records["later", "all", "calendar_relative"],
        ok,
    )
    rank_check(
        f"{sample}: earlier calendar CRPS to later gain",
        records["earlier", "all", "calendar_baseline"],
        records["later", "all", "calendar"],
        ok,
    )
    for k in ("cold", "hot"):
        x = records["earlier", k, "response"]
        for target in ("response", "calendar", "typical", "calendar_relative"):
            y = records["later", k, target]
            mask = ok & (counts["earlier", k] >= 5)
            if target == "response":
                mask = mask & (counts["later", k] >= 5)
            rank_check(f"{sample}: {k} response to {target}", x, y, mask)
        rank_check(
            f"{sample}: {k} gain vs calendar in both years",
            records["earlier", k, "calendar"],
            records["later", k, "calendar"],
            ok,
        )

for name in ("calendar", "typical"):
    rank_check(
        "earlier Chronos gain vs calendar to later LightGBM gain vs " + name,
        records["earlier", "all", "calendar"],
        records["later", "LightGBM_all", name],
        np.ones(sites, bool),
    )
    for k in ("cold", "hot"):
        rank_check(
            k + " response to later LightGBM gain vs " + name,
            records["earlier", k, "response"],
            records["later", "LightGBM_" + k, name],
            counts["earlier", k] >= 5,
        )
rank_check(
    "earlier Chronos gain to later gain vs calendar without all 18 dates",
    records["earlier", "all", "calendar"],
    records["later", "without_all_18_dates", "calendar"],
    np.ones(sites, bool),
)
for prior, future in [("cold", "hot"), ("hot", "cold")]:
    rank_check(
        f"{prior} response to opposite {future} gain",
        records["earlier", prior, "response"],
        records["later", future, "calendar"],
        counts["earlier", prior] >= 5,
    )
# Check whether the ranking depends on a few dates. Shared weights within year.
rboot = []
for key in ["all", "cold", "hot"]:
    for relative in (False, True):
        sims = []
        for year in ["earlier", "later"]:
            den, z, base = by_block[year, key]
            weights = np.random.default_rng(413 + (year == "later")).exponential(
                size=(draws, len(den))
            )
            assert z.shape[1] == sites
            sims.append((weights @ z) / (weights @ (base if relative else den)))
        x, y = [rankdata(v, axis=1) for v in sims]
        simulated = 1 - 6 * ((x - y) ** 2).sum(1) / (sites * (sites**2 - 1))
        lo, hi = np.quantile(simulated, [0.025, 0.975])
        col = "calendar_relative" if relative else "calendar"
        rboot.append(
            dict(
                group=key,
                metric=col,
                rho=spearmanr(records["earlier", key, col], records["later", key, col]).statistic,
                lo=lo,
                hi=hi,
            )
        )
pd.DataFrame(rboot).to_csv(B / "ranking_by_date.csv", index=False, float_format="%.7f")
for file, rows in [("forecast_gains", srows), ("year_to_year", rr), ("matched_days", method)]:
    pd.DataFrame(rows).to_csv(B / (file + ".csv"), index=False, float_format="%.7f")

# Display all groups, retaining the ceil(n/5) observations at each end.
group_rows = []
contrasts = []
for key in ("all", "cold", "hot"):
    prior = records["earlier", key, "calendar" if key == "all" else "response"]
    keep = np.ones(sites, bool) if key == "all" else counts["earlier", key] >= 5
    i = np.flatnonzero(keep)
    order = i[np.argsort(prior[i])]
    m = int(np.ceil(len(order) / 5))
    bins = [order[:m], *np.array_split(order[m:-m], 3), order[-m:]]
    den, z, _ = by_block["later", key]
    w = np.random.default_rng(413).exponential(size=(draws, len(den)))
    gains = w @ z / (w @ den)
    den_tree, z_tree, _ = by_block["later", "LightGBM_" + key]
    assert np.array_equal(den, den_tree)
    trees = w @ z_tree / (w @ den_tree)
    for model, vs, label in [
        ("Chronos-3 Large", gains, key),
        ("LightGBM", trees, "LightGBM_" + key),
    ]:
        u, v = np.quantile(vs[:, bins[-1]].mean(1) - vs[:, bins[0]].mean(1), [0.025, 0.975])
        impact = records["later", label, "calendar"]
        contrasts.append(
            dict(
                model=model,
                group=key,
                high_minus_low=impact[bins[-1]].mean() - impact[bins[0]].mean(),
                lower=u,
                upper=v,
            )
        )
    for k, idx in enumerate(bins, 1):
        u, v = np.quantile(trees[:, idx].mean(1), [0.025, 0.975])
        a, b = np.quantile(gains[:, idx].mean(1), [0.025, 0.975])
        group_rows.append(
            dict(
                condition=key,
                group=k,
                n=len(idx),
                mean_prior=prior[idx].mean(),
                gain=records["later", key, "calendar"][idx].mean(),
                lower=a,
                upper=b,
                tree_lo=u,
                tree_hi=v,
                trees=records["later", "LightGBM_" + key, "calendar"][idx].mean(),
            )
        )
pd.DataFrame(group_rows).to_csv(B / "by_group.csv", index=False, float_format="%.7f")

pd.DataFrame(contrasts).to_csv(B / "high_minus_low.csv", index=False, float_format="%.7f")
s = pd.DataFrame(srows)
for f, model in [("all", "large_c32768"), ("LightGBM_all", "lgb_long")]:
    local = s[(s.period == "later") & (s.group == f)].set_index("reference")
    benchmark = (
        pd.read_csv(B.parent / "analysis/temperatures.csv")
        .query("period=='test'")
        .set_index("model")
    )
    for ref, ext in [("calendar", "_flag" if f == "all" else ""), ("typical", "_tempclim")]:
        np.testing.assert_allclose(
            local.loc[ref, "ref_crps"], benchmark.loc[model + ext, "crps"], atol=1.0e-7
        )
        np.testing.assert_allclose(
            local.loc[ref, "issued_crps"], benchmark.loc[model + "_temp", "crps"], atol=1.0e-7
        )
print("Both models agree with the archived CRPS.")

# Compare the two historical measures on an identical roster. Resample trusts jointly.
valid = (counts["earlier", "cold"] >= 5) & (counts["earlier", "hot"] >= 5)
groups = [np.flatnonzero(valid & (trust == g)) for g in np.unique(trust[valid])]
rep = np.random.default_rng(413).integers(len(groups), size=(draws, len(groups)))
lookup = {}
for sample in rep:
    idx = np.concatenate([groups[g] for g in sample])
    lookup.setdefault(len(idx), []).append(idx)


def two_ranks(v):
    u = rankdata(v, axis=-1)
    u -= u.mean(-1, keepdims=True)
    u = u / np.sqrt((u * u).sum(-1, keepdims=True))
    return (u[..., :2, :] * u[..., 2:3, :]).sum(-1)


test = []
for k, other in [("cold", "hot"), ("hot", "cold")]:
    for tag in ("", "LightGBM_"):
        arr = np.array(
            [
                records["earlier", k, "response"],
                records["earlier", other, "response"],
                records["later", tag + k, "calendar"],
            ]
        )
        diag, off = two_ranks(arr[:, valid])
        sim = np.vstack(
            [two_ranks(arr[:, np.array(idx)].transpose(1, 0, 2)) for idx in lookup.values()]
        )
        lo, hi = np.quantile(sim[:, 0] - sim[:, 1], [0.025, 0.975])
        test.append(
            dict(
                model="LightGBM" if tag else "Chronos-3 Large",
                outcome=k,
                n=valid.sum(),
                trusts=len(groups),
                same=diag,
                opposite=off,
                difference=diag - off,
                lower=lo,
                upper=hi,
            )
        )
pd.DataFrame(test).to_csv(B / "cold_vs_hot.csv", index=False, float_format="%.7f")
