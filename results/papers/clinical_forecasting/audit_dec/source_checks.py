"""Reproduce the calendar, temperature reference and ranking checks on the older sample."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

B = Path(__file__).resolve().parent
repo = B.parents[3]
data = repo / "code/data/interim"
reports = repo / "code/reports"
f = reports / "temperature_response_forecast"
g = reports / "extreme_events"
old = pd.read_csv(f / "real_event_site_day_attribution.csv", parse_dates=["local_date"])
dates = (
    pd.read_parquet(f / "operational_audit/cache/chronos2_ifs_lag1.parquet", columns=["target"])
    .target.dt.tz_convert("Europe/London")
    .dt.tz_localize(None)
    .dt.normalize()
    .unique()
)
ev = pd.read_csv(g / "events.csv", parse_dates=["start", "end"])
chill = ev[(ev.group == "all sites") & (ev.type == "cold spell") & (ev.start >= "2025-06-01")]
full = pd.DatetimeIndex(
    np.concatenate([pd.date_range(r.start, r.end).to_numpy() for r in chill.itertuples()])
)
selected = old[old.event_type == "cold spell"].local_date.unique()
assert len(dates) == 69 and len(full) == 8 and len(selected) == 6
assert full.intersection(dates).tolist() == [pd.Timestamp("2026-01-02")]
assert full.intersection(dates).intersection(selected).empty
print("Cold spell dates, selected dates and stride overlap verified.")
# The numerator is a mean forecast contrast, the denominator an interpolated association.
weather = pd.read_parquet(
    data / "weather_daily.parquet", columns=["site_code", "date", "t_mean"]
).rename(columns={"date": "local_date"})
curve = pd.read_csv(reports / "weather_response/curve.csv")
curve = curve[(curve.outcome == "daily mean") & (curve.variable == "daily mean")].sort_values(
    "bin_mid"
)
z = old[(old.site_group != "on-site CHP") & old.variant.isin(["ifs", "era5"])].merge(
    weather, on=["site_code", "local_date"], how="left", validate="m:1"
)
for name, rows in z.groupby("site_group"):
    u = curve[curve.group == name]
    z.loc[rows.index, "estimated"] = np.interp(rows.t_mean, u.bin_mid, u.coef_pct)
out = []
for matched, sub in [(False, z), (True, z[z.obs_uplift_pct.notna()])]:
    for (model, variant, kind), rows in sub.groupby(["model", "variant", "event_type"]):
        out.append(
            dict(
                model=model,
                variant=variant,
                condition=kind,
                matched_only=matched,
                n=len(rows),
                observed_available=rows.obs_uplift_pct.count(),
                forecast=rows.pred_uplift_pct.mean(),
                curve=rows.estimated.mean(),
                ratio=100 * rows.pred_uplift_pct.mean() / rows.estimated.mean(),
            )
        )
pd.DataFrame(out).to_csv(B / "reference_sensitivity.csv", index=False, float_format="%.5f")


# A tied score receives its average rank. This is equivalent to averaging over tie orders.
def area(score, value):
    n = len(value)
    return ((n + 1 - rankdata(-score)) * value).sum() - (n + 1) * value.sum() / 2


meta = pd.read_csv(f / "site_metadata_91.csv")
non = set(meta[meta.site_group != "on-site CHP"].site_code)
hist = pd.read_csv(g / "event_site_days.csv", parse_dates=["date"])
hist["pct"] = 100 * (hist.kw / hist.ref_kw.clip(lower=1e-6) - 1)
hist = hist[hist.site_code.isin(non) & hist.pct.between(-100, 200)]
fields = pd.read_parquet(data / "dec_sites.parquet").set_index("site_code")
slopes = pd.read_csv(f / "parsimonious/explainable_site_slopes.csv").set_index("site_code")
check = []
for kind, certificate, slope in [
    ("cold spell", "dec_electric_heating_share", "cold_slope_pct_per_c"),
    ("heatwave", "dec_ac_share", "heat_slope_pct_per_c"),
]:
    df = hist[hist.type == kind]
    before = df[df.date < "2025-06-01"].groupby("site_code").pct.mean()
    after = df[df.date >= "2025-06-01"].groupby("site_code").pct.mean()
    idx = after.index.intersection(before.index)
    val = after.loc[idx].to_numpy()
    cert = fields[certificate].reindex(idx)
    for name, predictor in [
        ("history", before.loc[idx]),
        ("two slopes", slopes[slope].reindex(idx)),
        ("certificate", cert),
    ]:
        score = predictor.fillna(0).to_numpy()
        original = 100 * area(np.argsort(np.argsort(-score)) * -1, val) / area(val, val)
        check.append(
            dict(
                condition=kind,
                measure=name,
                n=len(idx),
                missing=predictor.isna().sum(),
                zeros_after_fill=(score == 0).sum(),
                ranking_percent=original,
                averaging_ties=100 * area(score, val) / area(val, val),
            )
        )
pd.DataFrame(check).to_csv(B / "ranking_checks.csv", index=False, float_format="%.4f")
