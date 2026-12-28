"""Aggregate estate patterns in observed imports, 1 June 2023 to 31 May 2025.

Mean kW uses every observed half-hour on ordinary-length days as in Figure 1c.
Complete days and non-holiday weekday variability are calculated separately.
Postcode links to operational ratings are a sensitivity check only.
"""

import numpy as np
import pandas as pd
from estate import DEST, INTERIM, PANEL, load_eric, roster
from scipy.stats import spearmanr


def observed():
    r = roster().sort_values("j")
    _, e = load_eric("2023_24", r)
    np.testing.assert_array_equal(r.j, np.arange(77))
    with np.load(PANEL / "panel.npz") as a:
        d = pd.DatetimeIndex(a["day"][::48])
        keep = (d >= "2023-06-01") & (d < "2025-06-01") & ~a["clock_change"][::48]
        wd = (d.weekday[keep] < 5) & ~a["holiday"][::48][keep].astype(bool)
        y = a["y"].reshape(len(d), 48, len(r))[keep].astype(float)
    assert keep.sum() == 727
    daily = y.sum(1)
    complete = np.isfinite(daily)
    assert complete.sum() == 52858
    a = r[["trust", "group", "postcode", "unique_pc"]].copy()
    a["trust"] = a.trust.str.strip()
    a["floor_m2"] = e.gia_m2.where(e.gia_m2 > 0)
    a["chp"] = np.select(
        [e.chp_units.gt(0), e.chp_units.eq(0)],
        ["Reported units", "Reported zero"],
        default="Unknown",
    )
    a["area"] = (
        pd.qcut(a.floor_m2, 3, labels=["Lower", "Middle", "Upper"])
        .astype("string")
        .fillna("Missing")
    )
    assert a.floor_m2.count() == 62 and a.chp.eq("Unknown").sum() == 20
    a["import_kw"] = 2 * np.nanmean(y, axis=(0, 1))
    a["complete_kw"] = np.nanmean(daily, 0) / 24
    a["median_daily_kw"] = np.nanmedian(daily, 0) / 24
    a["weekday_cv"] = 100 * np.nanstd(daily[wd], 0) / np.nanmean(daily[wd], 0)
    a["coverage_pct"] = 100 * complete.mean(0)
    a["half_hour_pct"] = 100 * np.isfinite(y).mean((0, 1))
    a["grid_w_m2"] = 1000 * a.import_kw / a.floor_m2
    # Compare upper-third groups on the same calendar support as a check on missing days.
    upper = (a.area.eq("Upper") & a.chp.ne("Unknown")).to_numpy(dtype=bool)
    common = wd & complete[:, upper].all(1)
    same = daily[common][:, upper]
    assert upper.sum() == 20 and common.sum() == 168
    a.loc[upper, "weekday_cv_common"] = 100 * same.std(0) / same.mean(0)
    a["common_weekdays"] = common.sum()
    a["common_months"] = d[keep][common].to_period("M").nunique()
    a["possible_weekdays"] = wd.sum()
    return a


def rated(a):
    # Reproduce estate.certificate_counts for a single rated building at a unique postcode.
    c = pd.read_parquet(INTERIM / "dec_certificates.parquet")
    date = pd.Timestamp("2025-05-30")
    c["date"] = c.nominated_date.fillna(c.registration_date)
    c = c[
        c.postcode_norm.isin(a.postcode)
        & c.registration_date.le(date)
        & c.valid_until.ge(date)
        & c.date.le(date)
    ].copy()
    c["building"] = c.uprn.fillna(
        "ADDR:" + c.address_line_1.str.upper().str.strip().str.replace(r"\s+", " ", regex=True)
    )
    c = c.dropna(subset=["building"]).sort_values(
        ["date", "registration_date", "certificate_number"]
    )
    c = c.drop_duplicates(["postcode_norm", "building"], keep="last")
    c = c[c.operational_rating.notna() & c.operational_rating.ne(9999)].copy()
    c = c[~c.postcode_norm.duplicated(keep=False)].set_index("postcode_norm")
    c["health"] = c.property_type.str.contains(
        r"hospital|clinic|health|medical", na=False, case=False
    )
    r = a[a.unique_pc].join(
        c[["operational_rating", "health", "floor_area_m2"]],
        on="postcode",
        how="inner",
        validate="one_to_one",
    )
    assert len(r) == 33 and r.health.sum() == 25
    r["rating_band"] = pd.cut(
        r.operational_rating, [-np.inf, 75, 100, np.inf], labels=["A_C", "D", "E_G"]
    )
    # Area concordance is a diagnostic only, never a proof of matching meter boundaries.
    r["area_agrees"] = (r.floor_area_m2 / r.floor_m2).between(0.8, 1.2)
    return r


def group_row(dimension, group, f):
    out = dict(
        dimension=dimension,
        group=group,
        sites=len(f),
        trusts=f.trust.nunique(),
        acute=f.group.eq("acute").sum(),
        area_known=f.floor_m2.count(),
        units=f.chp.eq("Reported units").sum(),
        zero=f.chp.eq("Reported zero").sum(),
        unknown=f.chp.eq("Unknown").sum(),
    )
    for name in [
        "floor_m2",
        "import_kw",
        "complete_kw",
        "median_daily_kw",
        "weekday_cv",
        "coverage_pct",
        "half_hour_pct",
        "grid_w_m2",
    ]:
        x = f[name].dropna()
        if len(x) >= 5:
            out.update(
                {
                    f"{name}_mean": x.mean(),
                    f"{name}_median": x.median(),
                    f"{name}_q25": x.quantile(0.25),
                    f"{name}_q75": x.quantile(0.75),
                }
            )
    return out


def associations(a):
    f = a.dropna(subset=["floor_m2"])
    rows = []
    for group, frame in [
        ("All", f),
        ("Complete days >=90%", f[f.coverage_pct >= 90]),
        ("Reported zero", f[f.chp == "Reported zero"]),
        ("Reported units", f[f.chp == "Reported units"]),
        ("Other inpatient", f[f.group == "other_inpatient"]),
        ("Other clinical", f[f.group == "other_clinical"]),
        ("Acute", f[f.group == "acute"]),
    ]:
        for metric in ["import_kw", "complete_kw", "median_daily_kw"]:

            def stats(z, metric=metric):
                # Elasticity describes the slope on Figure 1c's logarithmic axes.
                x, z_y = np.log(z.floor_m2), np.log(z[metric])
                slope, _ = np.polyfit(x, z_y, 1)
                return [spearmanr(x, z_y).statistic, slope, np.exp2(slope)]

            full = stats(frame)
            leave = np.array([stats(frame[frame.trust != t]) for t in frame.trust.unique()])
            rows.append(
                dict(
                    group=group,
                    measure=metric,
                    sites=len(frame),
                    trusts=frame.trust.nunique(),
                    rho=full[0],
                    log_log_slope=full[1],
                    ratio_per_area_doubling=full[2],
                    omit_trust_min_rho=leave[:, 0].min(),
                    omit_trust_max_rho=leave[:, 0].max(),
                    omit_trust_min_ratio=leave[:, 2].min(),
                    omit_trust_max_ratio=leave[:, 2].max(),
                )
            )
    return rows


def contrasts(a):
    rows = []
    for group, frame in [("All known", a), ("Upper", a[a.area == "Upper"])]:
        f = frame[frame.chp != "Unknown"]
        u = f[f.chp == "Reported units"]
        z = f[f.chp == "Reported zero"]
        common = set(u.trust) & set(z.trust)
        measures = [
            "floor_m2",
            "import_kw",
            "complete_kw",
            "median_daily_kw",
            "weekday_cv",
            "coverage_pct",
            "half_hour_pct",
            "grid_w_m2",
        ]
        if group == "Upper":
            measures.append("weekday_cv_common")
        for key in measures:
            loo = [
                u.loc[u.trust != t, key].mean() - z.loc[z.trust != t, key].mean()
                for t in f.trust.unique()
            ]
            paired = u.groupby("trust")[key].mean() - z.groupby("trust")[key].mean()
            assert paired.count() == len(common)
            rows.append(
                dict(
                    group=group,
                    measure=key,
                    units_sites=len(u),
                    zero_sites=len(z),
                    units_mean=u[key].mean(),
                    zero_mean=z[key].mean(),
                    units_median=u[key].median(),
                    zero_median=z[key].median(),
                    mean_difference=u[key].mean() - z[key].mean(),
                    omit_trust_min=min(loo),
                    omit_trust_max=max(loo),
                    common_trusts=len(common),
                    mean_within_common_trust_difference=paired.mean(),
                    possible_weekdays=f.possible_weekdays.iloc[0]
                    if key.startswith("weekday_cv")
                    else None,
                    common_weekdays=f.common_weekdays.iloc[0]
                    if key == "weekday_cv_common"
                    else None,
                    common_months=f.common_months.iloc[0] if key == "weekday_cv_common" else None,
                )
            )
    return rows


def dec_check(r):
    rows = []
    for group, x in [
        ("Unique postcode and one rated building", r),
        ("Healthcare description", r[r.health]),
        ("ERIC and DEC floor areas within 20%", r[r.area_agrees]),
    ]:
        for label, y in [
            ("All", x),
            ("A_C", x[x.rating_band == "A_C"]),
            ("D", x[x.rating_band == "D"]),
            ("E_G", x[x.rating_band == "E_G"]),
        ]:
            if label != "All" and len(x) != len(r):
                continue
            row = dict(
                group=group,
                band=label,
                sites=len(y),
                trusts=y.trust.nunique(),
                healthcare_keyword=y.health.sum(),
                area_known=y.floor_m2.count(),
                area_agrees=y.area_agrees.sum(),
                median_import_kw=y.import_kw.median(),
                median_grid_w_m2=y.grid_w_m2.median(),
            )
            if label == "All":
                for k in ["import_kw", "grid_w_m2"]:
                    z = y.dropna(subset=[k])
                    rho = spearmanr(z.operational_rating, z[k]).statistic
                    loo = [
                        spearmanr(q.operational_rating, q[k]).statistic
                        for t in z.trust.unique()
                        if len(q := z[z.trust != t]) > 2
                    ]
                    row.update(
                        {
                            f"{k}_rho": rho,
                            f"{k}_omit_trust_min": min(loo),
                            f"{k}_omit_trust_max": max(loo),
                        }
                    )
            rows.append(row)
    return rows


def run():
    a = observed()
    groups = [group_row("all", "All", a)]
    for name in ["group", "area", "chp"]:
        groups.extend(group_row(name, label, x) for label, x in a.groupby(name))
    upper = a[(a.area == "Upper") & (a.chp != "Unknown")]
    groups.extend(group_row("upper_chp", label, x) for label, x in upper.groupby("chp"))
    tables = dict(groups=groups, area=associations(a), chp=contrasts(a), dec=dec_check(rated(a)))
    for label, rows in tables.items():
        tab = pd.DataFrame(rows)
        tab.to_csv(DEST / f"estate_patterns_{label}.csv", index=False, float_format="%.8g")
    print(
        pd.DataFrame(groups)[
            [
                "dimension",
                "group",
                "sites",
                "area_known",
                "units",
                "zero",
                "unknown",
                "import_kw_median",
                "weekday_cv_median",
                "coverage_pct_median",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(tables["area"])
        .query("measure=='import_kw' or group=='All'")
        .round(3)
        .to_string(index=False)
    )
    print(pd.DataFrame(tables["chp"]).query("group=='Upper'").round(2).to_string(index=False))
    print(pd.DataFrame(tables["dec"]).round(2).to_string(index=False))


if __name__ == "__main__":
    run()
