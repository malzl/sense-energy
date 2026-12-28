"""Empirical peak timing from the existing panel. Run from repository root with .venv/bin/python.

Local outputs only. Site summaries use anonymous within-sample ranks and disclose neither
location, trust, name, size, absolute import nor dates of individual peaks.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SRC = ROOT / "results/experiments/hospital_forecast_v2"
RNG = np.random.default_rng(413)
REPS = 19999

roster = pd.read_csv(SRC / "roster.csv").sort_values("j")
assert np.array_equal(roster.j, np.arange(77))
trust = pd.factorize(roster.trust)[0]
acu = roster.acute.to_numpy()
inp = roster.inpatient.to_numpy() & ~acu
other = ~roster.inpatient.to_numpy()
hospital = acu | inp
assert (acu.sum(), inp.sum(), other.sum()) == (11, 26, 40)


def eric(year):
    data = pd.read_parquet(ROOT / f"code/data/interim/eric_{year}_site.parquet")
    return data.set_index("site_code").reindex(roster.site)


e23, e24, e25 = [eric(year) for year in ("2023_24", "2024_25", "2025_26")]
chp = e23.chp_units.to_numpy()
assert np.array_equal(roster.chp, chp > 0)
groups = {
    "Acute": acu,
    "Other inpatient": inp,
    "Other clinical": other,
    "Acute with CHP": acu & (chp > 0),
    "Acute without CHP": acu & (chp == 0),
}
panel = np.load(SRC / "panel.npz")
date = pd.DatetimeIndex(panel["day"][::48])
y = panel["y"].reshape(-1, 48, 77).astype(float)
y0 = panel["y0"].reshape(y.shape).astype(float)
valid = np.isfinite(y).all(1)
regular = ~panel["clock_change"][::48].astype(bool)
week = (date.weekday < 5) & ~panel["holiday"][::48].astype(bool)
first = regular & (date >= "2023-06-01") & (date < "2024-06-01")
second = regular & (date >= "2024-06-01") & (date < "2025-06-01")
hist = first | second
test = regular & (date >= "2025-06-01")
periods = {"History": hist, "2023-24": first, "2024-25": second, "Test": test}
assert (sum(hist), sum(hist & week), sum(test), valid[hist & week].sum()) == (727, 506, 340, 37097)
with np.load(SRC / "inputs/temperature_test_d01.npz") as f:
    weather = f["past"].reshape(y.shape).astype(float)
    assert np.isfinite(weather).all() and f["complete"].all()
    np.testing.assert_allclose(
        weather.mean(axis=1)[date.get_indexer(f["day"]), f["j"]], f["issued_mean"], atol=2e-5
    )


def categories(s):
    lo, hi = np.quantile(s[hist], [0.1, 0.9], axis=0)
    return s < lo, s > hi


cold, hot = categories(weather.mean(axis=1))
cold_am, _ = categories(weather[:, 16:24].mean(axis=1))
_, hot_pm = categories(weather[:, 24:36].mean(axis=1))
weather_groups = {
    "Cold day": cold,
    "Hot day": hot,
    "Moderate day": ~(cold | hot),
    "Cold morning": cold_am,
    "Hot afternoon": hot_pm,
}
seasons = {"Winter": date.month.isin([12, 1, 2]), "Summer": date.month.isin([6, 7, 8])}
bands = {"Morning": (8, 12), "Afternoon": (12, 18), "Evening": (18, 24), "Night": (0, 8)}
cutoffs = {"All": 1.0, "Top 10%": 0.1, "Top 5%": 0.05, "Top 1%": 0.01, "Maximum": 0.0}


def summarise_days(z):
    peak = z.max(axis=1)
    ties = z == peak[:, None, :]
    prob = ties / np.maximum(ties.sum(1, keepdims=True), 1)
    features = {k: prob[:, 2 * a : 2 * b, :].sum(1) for k, (a, b) in bands.items()}
    for k, item in {
        **weather_groups,
        **seasons,
        "Weekday": week,
        "Tied half-hours": ties.sum(1) > 1,
    }.items():
        features[k] = np.broadcast_to(item[:, None] if item.ndim == 1 else item, peak.shape)
    features["Cold and morning"] = features["Morning"] * cold
    features["Hot and afternoon"] = features["Afternoon"] * hot
    return peak, features


peak, features = summarise_days(y)


def ranks(peak, eligible, ceiling=False):
    """Use exact mass within each site, dividing ties at the cutoff uniformly."""
    found = eligible & np.isfinite(peak)
    n = found.sum(axis=0)
    vals = np.where(found, peak, -np.inf)
    ordered = np.sort(vals, axis=0)[::-1]
    result = {}
    for key, rate in cutoffs.items():
        total = np.where(n > 0, np.maximum(n * rate, 1), 0)
        if ceiling:
            total = np.ceil(total)
        cutoff = ordered[np.maximum(np.ceil(total).astype(int) - 1, 0), np.arange(len(n))]
        above = found & (peak > cutoff)
        at = found & (peak == cutoff)
        portion = (total - above.sum(0)) / np.maximum(at.sum(0), 1)
        w = above + at * portion
        np.testing.assert_allclose(w.sum(0), total)
        assert np.all((w >= 0) & (w <= 1))
        result[key] = w
    return result


def reduce(w, feat):
    s = w.sum(0)
    return pd.DataFrame(
        {name: 100 * (w * one).sum(0) / np.where(s > 0, s, np.nan) for name, one in feat.items()}
    )


summary = []


def grouped(period, sample, label, w, data, grp=groups):
    for name, m in grp.items():
        mask = m & (w.sum(0) > 0)
        if not mask.any():
            continue
        row = dict(
            period=period,
            sample=sample,
            peak_set=label,
            group=name,
            sites=mask.sum(),
            trusts=np.unique(trust[mask]).size,
            selected_site_days=(w[:, mask] > 0).sum(),
            effective_weight=w[:, mask].sum(),
            distinct_dates=(w[:, mask].sum(1) > 0).sum(),
        )
        row.update(data.loc[mask].mean().to_dict())
        summary.append(row)


def write(name, data):
    pd.DataFrame(data).to_csv(HERE / (name + ".csv"), index=False, float_format="%.8g")


estimates = {}
weights = {}
for period, days in periods.items():
    for sample, include in [("All days", days), ("Ordinary weekdays", days & week)]:
        for label, w in ranks(peak, include[:, None]).items():
            data = reduce(w, features)
            assert np.allclose(data[list(bands)].sum(axis=1), 100)
            k = period, sample, label
            grouped(*k, w, data)
            estimates[k] = data
            weights[k] = w
        for label, flag in weather_groups.items():
            w = valid & include[:, None] & flag
            data = reduce(w, features)
            k = period, sample, label
            grouped(*k, w, data)
            estimates[k] = data
            weights[k] = w
write("peak_timing", summary)
base = estimates["History", "Ordinary weekdays", "All"]["Morning"].to_numpy()
assert np.round([base[acu].mean(), base[inp].mean(), base[other].mean()]).tolist() == [68, 46, 57]
v = pd.DataFrame(summary)
print(
    v.query("group=='Acute' and period in ('History','Test') and sample=='All days'")[
        [
            "period",
            "peak_set",
            "sites",
            "selected_site_days",
            "Morning",
            "Afternoon",
            "Cold day",
            "Hot day",
        ]
    ]
    .round(1)
    .to_string(index=False)
)
print(
    v.query(
        "group=='Acute' and sample=='Ordinary weekdays' and peak_set in ('All','Top 1%','Maximum')"
    )[
        [
            "period",
            "peak_set",
            "sites",
            "selected_site_days",
            "Morning",
            "Afternoon",
            "Cold day",
            "Hot day",
        ]
    ]
    .round(1)
    .to_string(index=False)
)
# Contrasts condition on the dates observed. Resampling trusts retains all sites in each trust,
# including one trust with sites in both inpatient cohorts.
m = np.arange(len(roster))
clin_trusts = np.unique(trust[hospital])
counts = RNG.multinomial(len(clin_trusts), np.repeat(1 / len(clin_trusts), len(clin_trusts)), REPS)
cluster = counts @ (clin_trusts[:, None] == trust[None, :]).astype(float)
site_draws = np.zeros_like(cluster)
for mask in [acu, inp]:
    site_draws[:, mask] = RNG.multinomial(mask.sum(), np.repeat(1 / mask.sum(), mask.sum()), REPS)


def stat(x, group, draws):
    keep = group & np.isfinite(x)
    w = draws[:, keep]
    den = w.sum(1)
    return w @ x[keep] / np.where(den > 0, den, np.nan)


def interval(x):
    return np.nanquantile(x, [0.025, 0.975])


def one_row(x, group):
    value = x[group]
    by_trust = np.array([np.nanmean(x[group & (trust == g)]) for g in np.unique(trust[group])])
    return np.nanmean(value), np.nanmean(by_trust)


def analyse(x, group):
    y, z = one_row(x, group)
    return y, z, stat(x, group, cluster), stat(x, group, site_draws)


def record(where, kind, v, u, t, s):
    lo, hi = interval(t)
    low, high = interval(s)
    where.append(
        {
            "comparison": kind,
            "mean": v,
            "equal_trust": u,
            "trust_lo": lo,
            "trust_hi": hi,
            "trust_draws": np.isfinite(t).sum(),
            "site_lo": low,
            "site_hi": high,
            "site_draws": np.isfinite(s).sum(),
        }
    )


def difference(a, b):
    return [c - d for c, d in zip(a, b, strict=True)]


intervals = []
for (period, sample, label), data in estimates.items():
    if sample == "Ordinary weekdays" and label not in cutoffs:
        continue
    for band in ["Morning", "Afternoon"]:
        rows = []
        values = data[band].to_numpy()
        if not np.isfinite(values[hospital]).all():
            continue
        A = analyse(values, acu)
        B = analyse(values, inp)
        record(rows, "Acute", *A)
        record(rows, "Other inpatient", *B)
        record(rows, "Acute minus other inpatient", *difference(A, B))
        if label != "All":
            all_days = estimates[period, sample, "All"][band].to_numpy()
            record(rows, "Acute minus all", *analyse(values - all_days, acu))
        if label in ("Cold day", "Cold morning"):
            other_label = "Hot day" if label == "Cold day" else "Hot afternoon"
            hot_measure = estimates[period, sample, other_label][band].to_numpy()
            record(rows, "Acute cold minus hot", *analyse(values - hot_measure, acu))
        for row in rows:
            intervals.append(dict(period=period, sample=sample, peak_set=label, band=band, **row))
write("uncertainty", intervals)
q = pd.DataFrame(intervals)
print(
    q.query(
        "period=='History' and sample=='Ordinary weekdays' and peak_set=='All' and band=='Morning'"
    )
    .round(2)
    .to_string(index=False)
)
print(
    q.query(
        "period in ('History','Test') and sample=='All days' and peak_set in ('Top 1%', 'Cold day') and band=='Morning' and comparison in ('Acute','Acute cold minus hot','Acute minus all')"
    )
    .round(2)
    .to_string(index=False)
)
omissions = []
for (period, sample, label), data in estimates.items():
    if period not in ["History", "Test"] or label not in [
        "All",
        "Top 1%",
        "Top 5%",
        "Top 10%",
        "Maximum",
    ]:
        continue
    values = data["Morning"].to_numpy()
    for unit, indices in [
        ("Acute hospital", m[acu]),
        ("Other inpatient site", m[inp]),
        ("Trust", clin_trusts),
    ]:
        grp = trust if unit == "Trust" else m
        L = np.array([[values[g & (grp != j)].mean() for j in indices] for g in [acu, inp]])
        v = L[0] - L[1]
        omissions.append(
            dict(
                period=period,
                sample=sample,
                peak_set=label,
                unit=unit,
                omissions=len(indices),
                min_acute=L[0].min(),
                max_acute=L[0].max(),
                min_difference=v.min(),
                max_difference=v.max(),
            )
        )
write("leave_one_out", omissions)
print(
    pd.DataFrame(omissions)
    .query("period=='History' and sample=='Ordinary weekdays' and peak_set=='All'")
    .round(2)
    .to_string(index=False)
)
# Fixed anonymous ordering by the ordinary weekday reference percentage, not original roster order.
anon = m[acu][np.argsort(base[acu])[::-1]]
by_site = []
for period, days in periods.items():
    for idx, j in enumerate(anon):
        item = dict(
            hospital=f"{idx + 1:02d}",
            period=period,
            complete_days=valid[days, j].sum(),
            possible_days=days.sum(),
            weekdays=valid[days & week, j].sum(),
            ordinary_morning=estimates[period, "Ordinary weekdays", "All"]["Morning"][j],
            history_difference_excluding_site=base[acu & (m != j)].mean() - base[inp].mean(),
        )
        for label in ["All", "Top 10%", "Top 5%", "Top 1%", "Maximum", "Cold day", "Hot day"]:
            key = period, "All days", label
            clean = label.lower().replace(" ", "_").replace("%", "pct")
            item[clean + "_morning"] = estimates[key]["Morning"][j]
            item[clean + "_afternoon"] = estimates[key]["Afternoon"][j]
        item["top_1pct_days"] = (weights[period, "All days", "Top 1%"][:, j] > 0).sum()
        probs = estimates[period, "All days", "Maximum"].iloc[j]
        item["maximum_period"] = "/".join(band for band in bands if probs[band] > 0)
        by_site.append(item)
write("acute_profiles", by_site)
p = pd.DataFrame(by_site)
print(
    p.query("period=='History'")[
        [
            "hospital",
            "complete_days",
            "ordinary_morning",
            "top_1pct_morning",
            "cold_day_morning",
            "hot_day_morning",
            "maximum_period",
        ]
    ]
    .round(1)
    .to_string(index=False)
)


# Sensitivity to integer counts, tie handling, isolated spikes, incomplete days and site coverage.
def uncertainty_limits(x, sel, mask, rate):
    # For any assignment of missing days, at least K-M of the highest observed peaks enter
    # a tail of total weight K if M days were incomplete. Apply the same rule to the complement.
    def lower(i):
        z = sel & np.isfinite(peak[:, i])
        miss = sel.sum() - z.sum()
        k = max(sel.sum() * rate, 1)
        if miss >= k:
            return np.array([0.0, 100.0])
        needed = k - miss
        vals = peak[z, i]
        cutoff = np.sort(vals)[-int(np.ceil(needed))]
        above = vals > cutoff
        at = vals == cutoff
        keep = above + at * (needed - above.sum()) / at.sum()
        return np.array([keep @ x[z, i], keep @ x[z, i] + miss]) * 100 / k

    return np.mean([lower(i) for i in m[mask]], axis=0)


sens = []


def measure(method, period, sample, label, w, feat, ok=None):
    if ok is None:
        ok = np.ones(77, bool)
    new = reduce(w, feat)
    g = acu & ok & (w.sum(0) > 0)
    h = inp & ok & (w.sum(0) > 0)
    item = dict(
        method=method,
        period=period,
        sample=sample,
        peak_set=label,
        n_acute=g.sum(),
        n_other=h.sum(),
        acute_morning=new.loc[g, "Morning"].mean(),
        other_morning=new.loc[h, "Morning"].mean(),
        acute_afternoon=new.loc[g, "Afternoon"].mean(),
        days_with_weight=(w[:, g] > 0).sum(),
        distinct_dates=(w[:, g].sum(1) > 0).sum(),
    )
    item["difference"] = item["acute_morning"] - item["other_morning"]
    sens.append(item)


def tie_rule(last):
    t = y == peak[:, None, :]
    slot = 47 - np.argmax(t[:, ::-1, :], axis=1) if last else np.argmax(t, axis=1)
    return {k: (slot >= 2 * a) & (slot < 2 * b) for k, (a, b) in bands.items()}


partial = y.copy()
partial[np.isnan(partial)] = -np.inf
partial = np.where((np.isfinite(y).sum(axis=1) >= 46)[:, None, :], partial, np.nan)
# Reject a day in a deliberately conservative sensitivity if the highest slot exceeds
# both neighbouring readings by 50%. Endpoints have a single within-day neighbour.
left = np.concatenate([np.zeros_like(y[:, :1]), y[:, :-1]], axis=1)
right = np.concatenate([y[:, 1:], np.zeros_like(y[:, :1])], axis=1)
isolated = ((y == peak[:, None, :]) & (y > np.maximum(left, right) * 1.5)).any(axis=1)
pzero, fzero = summarise_days(y0)
ppart, fpart = summarise_days(partial)
ftie1, ftie2 = tie_rule(False), tie_rule(True)
bounds = []
for period, days in periods.items():
    for sample, sel in [("All days", days), ("Ordinary weekdays", days & week)]:
        for label, rate in cutoffs.items():
            w = weights[period, sample, label]
            measure("Complete days", period, sample, label, w, features)
            measure("Earliest tied peak", period, sample, label, w, ftie1)
            measure("Latest tied peak", period, sample, label, w, ftie2)
            for pct in [0.9, 0.95]:
                measure(
                    f"At least {pct:.0%} complete days",
                    period,
                    sample,
                    label,
                    w,
                    features,
                    valid[sel].mean(0) >= pct,
                )
            low_a, high_a = uncertainty_limits(features["Morning"], sel, acu, rate)
            low_b, high_b = uncertainty_limits(features["Morning"], sel, inp, rate)
            bounds.append(
                dict(
                    period=period,
                    sample=sample,
                    peak_set=label,
                    acute_lo=low_a,
                    acute_hi=high_a,
                    other_lo=low_b,
                    other_hi=high_b,
                    difference_lo=low_a - high_b,
                    difference_hi=high_a - low_b,
                )
            )
        for name, value, feat, ceil in [
            ("Top count rounded up", peak, features, True),
            ("Original zeros retained", pzero, fzero, False),
            ("At least 46 readings", ppart, fpart, False),
            ("Exclude isolated peaks", np.where(isolated, np.nan, peak), features, False),
        ]:
            for label, w in ranks(value, sel[:, None], ceil).items():
                measure(name, period, sample, label, w, feat)
write("sensitivity", sens)
write("missing_bounds", bounds)
print(
    pd.DataFrame(sens)
    .query("period in ('History','Test') and sample=='All days' and peak_set=='Top 1%'")
    .round(1)
    .to_string(index=False)
)
# Complete financial years aligned with the two ERIC returns that include reported CHP output.
generation = []
for tag, yr, e in [("2024/25", 2024, e24), ("2025/26", 2025, e25)]:
    sel = regular & (date >= f"{yr}-04-01") & (date < f"{yr + 1}-04-01")
    for classification, keys in [
        ("CHP", ["chp_elec_output_kwh"]),
        ("CHP or solar", ["chp_elec_output_kwh", "solar_generated_kwh"]),
    ]:
        output = e[keys].copy()
        output.loc[e.chp_units.eq(0), "chp_elec_output_kwh"] = 0.0
        anygen = output.gt(0).any(axis=1).to_numpy()
        no = output.eq(0).all(axis=1).to_numpy()
        for status, group in [
            ("Positive output", acu & anygen),
            ("No unit or zero output", acu & no),
        ]:
            if group.sum() < 2:
                continue  # do not provide a one-site generation profile
            for label, w in ranks(peak, sel[:, None]).items():
                r = reduce(w, features)
                generation.append(
                    dict(
                        year=tag,
                        output=classification,
                        category=status,
                        sites=group.sum(),
                        peak_set=label,
                        complete_days=valid[sel][:, group].sum(),
                        possible_days=sel.sum() * group.sum(),
                        morning=r.loc[group, "Morning"].mean(),
                        afternoon=r.loc[group, "Afternoon"].mean(),
                    )
                )
write("reported_generation", generation)
# Describe the joint timing and weather of the selected tail from the full day pool.
joint = []
for period, _days in periods.items():
    for label in cutoffs:
        w = weights[period, "All days", label]
        numer = w[:, acu]
        denominator = numer.sum(0)
        for tag, flag in weather_groups.items():
            ww = numer * flag[:, acu]
            total = (ww.sum(0) / denominator).mean()
            data = dict(
                period=period,
                peak_set=label,
                forecast_category=tag,
                sites=(ww.sum(0) > 0).sum(),
                selected_days=(ww > 0).sum(),
                distinct_dates=(ww.sum(1) > 0).sum(),
                share=100 * total,
            )
            for band in bands:
                pband = ((ww * features[band][:, acu]).sum(0) / denominator).mean()
                data[band] = 100 * pband / total if total > 0 else np.nan
            joint.append(data)
write("acute_weather_within_tail", joint)
print(
    pd.DataFrame(joint)
    .query("period in ('History','Test') and peak_set=='Top 1%'")
    .round(1)
    .to_string(index=False)
)


# Resample 14-day calendar blocks together across sites. The ranked distribution changes
# with the block weights, so form weighted quantiles again within each draw and site.
def block_draws(days, draws=3999):
    D = np.flatnonzero(days)
    block = (D - D[0]) // 14
    w = RNG.exponential(size=(draws, block.max() + 1))
    row = {}
    for title in [
        "All",
        "Top 1%",
        "Top 5%",
        "Cold day",
        "Hot day",
        "Ordinary weekdays",
        "Cold minus hot",
        "Top 1% cold or hot",
        "All cold or hot",
        "Tail enrichment",
    ]:
        row[title] = np.zeros((draws, 77))
    for j in m[hospital]:
        sel = D[valid[D, j]]
        v = peak[sel, j]
        mshare = 100 * features["Morning"][sel, j]
        extreme = 100 * (cold | hot)[sel, j].astype(float)
        ww = w[:, block[valid[D, j]]]
        denom = ww.sum(1)
        row["All"][:, j] = ww @ mshare / denom
        row["All cold or hot"][:, j] = ww @ extreme / denom
        for title, condition in (
            ("Cold day", cold[sel, j]),
            ("Hot day", hot[sel, j]),
            ("Ordinary weekdays", week[sel]),
        ):
            sub = ww[:, condition]
            row[title][:, j] = sub @ mshare[condition] / sub.sum(1)
        row["Cold minus hot"][:, j] = row["Cold day"][:, j] - row["Hot day"][:, j]
        groups = np.unique(v, return_inverse=True)[1]
        # Aggregate equally high daily maxima before retaining fractional weight at the cutoff.
        order = np.argsort(groups)[::-1]
        start = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1]
        obs = ww[:, order]
        mass = np.add.reduceat(obs, start, axis=1)
        higher = np.cumsum(mass, axis=1) - mass
        numer = np.add.reduceat(obs * mshare[order], start, axis=1)
        num_extreme = np.add.reduceat(obs * extreme[order], start, axis=1)
        for label, frac in [("Top 1%", 0.01), ("Top 5%", 0.05)]:
            k = denom * frac
            select = np.clip((k[:, None] - higher) / mass, 0, 1)
            row[label][:, j] = (select * numer).sum(1) / k
            if label == "Top 1%":
                row["Top 1% cold or hot"][:, j] = (select * num_extreme).sum(1) / k
                row["Tail enrichment"][:, j] = (
                    row["Top 1% cold or hot"][:, j] - row["All cold or hot"][:, j]
                )
    return row


calendar = []
for period, days in [("History", hist), ("Test", test)]:
    samples = block_draws(days)
    for title, array in samples.items():

        def estimate_for(M, G, array=array):
            return (M[:, G] * array[:, G]).sum(1) / M[:, G].sum(1)

        for mode, method in [
            ("Calendar blocks", np.ones_like(array)),
            ("Calendar and trusts", cluster[: len(array)]),
        ]:
            A = estimate_for(method, acu)
            B = estimate_for(method, inp)
            for label, draw in [("Acute", A), ("Other inpatient", B), ("Difference", A - B)]:
                lo, hi = interval(draw)
                calendar.append(
                    dict(
                        period=period,
                        metric=title,
                        group=label,
                        method=mode,
                        lo=lo,
                        hi=hi,
                        draws=np.isfinite(draw).sum(),
                    )
                )
write("block_checks", calendar)
print(
    pd.DataFrame(calendar)
    .query(
        "method=='Calendar and trusts' and ((group=='Acute' and metric in ('Cold minus hot','Tail enrichment','Top 1%')) or (group=='Difference' and metric=='Ordinary weekdays'))"
    )
    .round(1)
    .to_string(index=False)
)


# Compare weather extremes to moderate days within the same site, year, month and
# day of week. Reweight controls to the distribution of exposed days in each draw.
def weather_match(period, days, label, event, moderate, band, draws=3999):
    genuine = days & ~panel["holiday"][::48].astype(bool)
    eligible = event & valid & genuine[:, None] & acu[None, :]
    outcome = 100 * features[band]
    # Exclude clock changes already removed by the 'days' mask.
    stratum = pd.factorize((date.year * 12 + date.month) * 7 + date.weekday)[0]
    shared = RNG.exponential(size=(draws, len(date) // 14 + 1))
    shared[0, :] = 1.0
    weekblock = (np.arange(len(date)) - np.flatnonzero(days)[0]) // 14
    obs = np.zeros((draws, 77))
    ref = np.zeros_like(obs)
    support = np.zeros_like(valid)
    controls = np.zeros_like(valid)
    for j in m[acu]:
        total = np.zeros(draws)
        for k in np.unique(stratum[eligible[:, j]]):
            ex = (stratum == k) & eligible[:, j]
            co = (stratum == k) & moderate[:, j] & valid[:, j] & genuine
            if not co.any():
                continue
            support[:, j] |= ex
            controls[:, j] |= co
            a = shared[:, weekblock[ex]]
            b = shared[:, weekblock[co]]
            mass = a.sum(1)
            total += mass
            obs[:, j] += a @ outcome[ex, j]
            ref[:, j] += mass * (b @ outcome[co, j]) / b.sum(1)
        assert np.all(total > 0)
        obs[:, j] /= total
        ref[:, j] /= total
    change = obs - ref
    lo, hi = interval(stat(change[0], acu, cluster))
    wt = cluster[1:draws, :][:, acu]
    adjusted = (wt * change[1:, acu]).sum(1) / wt.sum(1)
    lo2, hi2 = interval(adjusted)
    return dict(
        period=period,
        weather=label,
        band=band,
        sites=acu.sum(),
        higher=(change[0, acu] > 0).sum(),
        eligible=eligible.sum(),
        matched=support.sum(),
        dates=support.any(1).sum(),
        controls=controls.sum(),
        moderate=ref[0, acu].mean(),
        extreme=obs[0, acu].mean(),
        difference=change[0, acu].mean(),
        trust_lo=lo,
        trust_hi=hi,
        calendar_trust_lo=lo2,
        calendar_trust_hi=hi2,
        draws=np.isfinite(adjusted).sum(),
    )


am_low, am_high = categories(weather[:, 16:24].mean(1))
pm_low, pm_high = categories(weather[:, 24:36].mean(1))
matched = []
for period, days in [("History", hist), ("Test", test)]:
    for label, flag, normal in [
        ("Cold day", cold, ~(cold | hot)),
        ("Hot day", hot, ~(cold | hot)),
        ("Cold morning", am_low, ~(am_low | am_high)),
        ("Hot afternoon", pm_high, ~(pm_low | pm_high)),
    ]:
        for response in ("Morning", "Afternoon"):
            matched.append(weather_match(period, days, label, flag, normal, response))
write("weather_matched", matched)
print(pd.DataFrame(matched).round(1).to_string(index=False))
