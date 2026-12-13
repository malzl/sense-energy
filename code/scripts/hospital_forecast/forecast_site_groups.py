"""Compare hospital forecast scores within clinical, demand-shape and DEC groups.

The archive's forecasts have identical original test readings at each lead.
Groups are fixed before the first test issue. Only aggregate summaries are saved.
"""

import argparse

import numpy as np
import pandas as pd
from design import DATES, OUT, TZ
from engineered_scores import SitePanel
from horizon_design import LEADS

from sense_energy.config import DATA_DIR
from sense_energy.data.dec import latest_per_building

STUDY = OUT / "main"
DEST = STUDY / "site_groups"
CUTOFF = pd.Timestamp("2024-12-31")
BANDS = ["A–C", "D", "E–G"]
USES = {
    "Day hospital": "Day hospital or community clinic without beds",
    "Community hospital / clinic (no inpatient beds)": "Day hospital or community clinic without beds",
    "Mental Health (including Specialist services)": "Mental health",
    "Mental Health and Learning Disabilities": "Mental health",
    "Medical / Treatment centre /clinic": "Treatment centre or clinic",
    "General acute hospital": "General acute hospital",
    "Healthcare (general)": "General healthcare",
}


def current_buildings(certs, postcodes, cutoff):
    eligible = certs.loc[
        certs.postcode_norm.isin(postcodes)
        & certs.registration_date.le(cutoff)
        & certs.valid_until.ge(cutoff)
    ]
    return latest_per_building(eligible, until=cutoff).dropna(subset="operational_rating")


def postcode_bands(buildings, postcodes):
    """Assign a broad band only when all rated buildings agree at that postcode."""
    cat = pd.cut(buildings.operational_rating, [-np.inf, 75, 100, np.inf], labels=BANDS)
    by_postcode = cat.groupby(buildings.postcode_norm, observed=True)
    return postcodes.map(
        by_postcode.first().astype(object).where(by_postcode.nunique().eq(1), "Mixed")
    ).fillna("No match")


def site_band_codes(certs, postcodes, cutoff):
    """Use certificates registered through cutoff, valid on that date. Retain the site index."""
    return postcode_bands(current_buildings(certs, postcodes, cutoff), postcodes)


def shape_groups(arrays, sites):
    """Assign the 96-slot training profiles to the benchmark's saved K-means centres."""
    local = pd.to_datetime(arrays["utc"], unit="ns", utc=True).tz_convert(TZ)
    date = local.tz_localize(None).normalize()
    start, end = DATES["main"][:2]
    train = (date >= start) & (date <= end)
    slot = (local.dayofweek >= 5) * 48 + local.hour * 2 + local.minute // 30
    shape = pd.DataFrame(arrays["y"][train], columns=sites).groupby(slot[train]).mean().T
    shape = shape.div(shape.mean(axis=1), axis=0)
    centres = pd.read_csv(STUDY / "load_cluster_profiles.csv", index_col="cluster")
    distances = ((shape.to_numpy()[:, None] - centres.to_numpy()) ** 2).sum(axis=2)
    group = pd.Series(centres.index.to_numpy()[distances.argmin(axis=1)], index=sites)
    # Exact recovery of the original partition (centres were fit only on training dates).
    np.testing.assert_allclose(shape.groupby(group).mean(), centres, rtol=2e-6)
    ratio = centres.iloc[:, 48:].mean(axis=1) / centres.iloc[:, :48].mean(axis=1)
    return group, ratio


def per_site(panel, grid, lead, model, levels=None):
    if levels is None:
        _, blocks = panel.evaluate(grid)
    else:
        from uncertainty import crps

        q = grid[panel.mask]
        lo, med, hi = [q[:, list(levels).index(p)] for p in (0.1, 0.5, 0.9)]
        blocks = {
            "site_ncrps": panel.collect(crps(panel.y, q, levels)),
            "site_nmae": panel.collect(abs(med - panel.y)),
            "coverage80": panel.collect((lo <= panel.y) & (panel.y <= hi)),
        }
    counts = panel.n.sum(axis=0)
    volumes = panel.total.sum(axis=0)
    return pd.DataFrame(
        dict(
            lead=lead,
            model=model,
            site=panel.names,
            readings=counts,
            site_ncrps=100 * blocks["site_ncrps"].sum(axis=0) / volumes,
            site_nmae=100 * blocks["site_nmae"].sum(axis=0) / volumes,
            coverage80=100 * blocks["coverage80"].sum(axis=0) / counts,
        )
    )


def site_scores(test, arrays, large=False, native=False):
    rows = []
    if large:
        for lead in LEADS:
            dest = STUDY / "chronos3" / ("native" if native else "large") / f"d{lead:02d}"
            with (
                np.load(dest / "large_c32768.npz") as full,
                np.load(dest / "large_c672.npz") as short,
            ):
                indices = full["row"]
                np.testing.assert_array_equal(indices, short["row"])
                panel = SitePanel(test.iloc[indices], arrays)
                for model, pack in (("large_c32768", full), ("large_c672", short)):
                    rows.append(
                        per_site(
                            panel, pack["forecast"], lead, model, pack["levels"] if native else None
                        )
                    )
    else:
        rows.append(pd.read_csv(STUDY / "horizons/per_site.csv"))
        panel = SitePanel(test, arrays)
        for lead in LEADS:
            grid = np.load(STUDY / f"chronos3/d{lead:02d}/base_c672.npy", mmap_mode="r")
            rows.append(per_site(panel, grid, lead, "chronos3_base_c672"))
    combined = pd.concat(rows, ignore_index=True)
    totals = combined.groupby(["model", "lead"]).readings.sum()
    assert totals.eq(239703).all()
    return combined


def group_results(scores, key):
    return (
        scores.groupby(["model", "lead", key], observed=True)
        .agg(
            sites=("site", "nunique"),
            trusts=("organisation_name", "nunique"),
            readings=("readings", "sum"),
            site_ncrps=("site_ncrps", "mean"),
            q25=("site_ncrps", lambda x: x.quantile(0.25)),
            q75=("site_ncrps", lambda x: x.quantile(0.75)),
            site_nmae=("site_nmae", "mean"),
            mean_site_coverage80=("coverage80", "mean"),
        )
        .rename_axis(index=["model", "lead", "group"])
        .reset_index()
        .assign(grouping=key)
    )


def contrast(scores, label, low, high):
    """Equal-site contrast. Bootstrap participating trusts jointly in both groups."""
    data = scores[scores[label].isin([low, high])]
    trusts = sorted(data.organisation_name.unique())
    draws = np.random.default_rng(413).multinomial(
        len(trusts), np.repeat(1 / len(trusts), len(trusts)), size=3999
    )
    results = []
    for (model, lead), frame in data.groupby(["model", "lead"], sort=False):
        boot = []
        observed = []
        for category in (low, high):
            part = frame.loc[frame[label].eq(category)]
            by_trust = part.groupby("organisation_name").site_ncrps.agg(["sum", "count"])
            by_trust = by_trust.reindex(trusts, fill_value=0)
            n = draws @ by_trust["count"].to_numpy()
            score = draws @ by_trust["sum"].to_numpy()
            boot.append(np.divide(score, n, out=np.full_like(score, np.nan), where=n > 0))
            observed.append(part.site_ncrps.mean())
        delta = boot[1] - boot[0]
        lower, upper = np.nanquantile(delta, [0.025, 0.975])
        results.append(
            dict(
                model=model,
                lead=lead,
                grouping=label,
                group=high,
                reference=low,
                difference=observed[1] - observed[0],
                lower=lower,
                upper=upper,
                trusts=len(trusts),
                valid_draws=int(np.isfinite(delta).sum()),
            )
        )
    return pd.DataFrame(results)


def main(large=False, native=False):
    roster = pd.read_csv(STUDY / "roster.csv").set_index("site")
    test = pd.read_parquet(STUDY / "issues.parquet").query("split == 'test'").reset_index(drop=True)
    np.testing.assert_array_equal(
        test[["j", "site"]].drop_duplicates().sort_values("j").site, roster.index
    )
    with np.load(STUDY / "panel.npz") as archive:
        arrays = {key: archive[key] for key in ["utc", "y"]}
    clusters, ratios = shape_groups(arrays, roster.index)
    groups = roster[["organisation_name"]].copy()
    groups["type"] = roster.site_use_type.map(USES).fillna("Other clinical types")
    groups["cluster"] = clusters.astype(str)
    postcodes = pd.read_parquet(DATA_DIR / "interim/dec_sites.parquet").set_index("site_code")
    pc = postcodes.postcode_norm.reindex(roster.index)
    certs = pd.read_parquet(DATA_DIR / "interim/dec_certificates.parquet")
    current = current_buildings(certs, pc, CUTOFF)
    groups["dec"] = postcode_bands(current, pc)
    single = current.groupby("postcode_norm", sort=False).building.transform("size").eq(1)
    groups["dec_one_building"] = postcode_bands(current[single], pc)
    clinical = current.property_type.str.contains("Hospital|Clinic", case=False, na=False)
    groups["dec_hospital_clinic"] = postcode_bands(current[clinical], pc)
    assert len(current) == 57 and groups.dec.ne("No match").sum() == 46
    source = site_scores(test, arrays, large, native).join(
        groups, on="site", validate="many_to_one"
    )
    summaries = pd.concat(
        [group_results(source, key) for key in groups.columns[1:]], ignore_index=True
    )
    summaries["training_weekend_weekday_pct"] = summaries.group.where(
        summaries.grouping.eq("cluster")
    ).map({str(k): 100 * v for k, v in ratios.items()})
    diffs = pd.concat(
        [
            contrast(source, key, BANDS[0], BANDS[-1])
            for key in ["dec", "dec_one_building", "dec_hospital_clinic"]
        ]
        + [contrast(source, "cluster", "3", "1")],
        ignore_index=True,
    )
    dest = STUDY / "chronos3/large/site_groups" if large else DEST
    if native:
        dest = dest / "native"
    dest.mkdir(parents=True, exist_ok=True)
    for filename, frame in [("group_scores", summaries), ("contrasts", diffs)]:
        tmp = dest / f"{filename}.tmp"
        frame.to_csv(tmp, index=False)
        tmp.replace(dest / f"{filename}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--large", action="store_true", help="Compare the two Chronos-3 Large history lengths."
    )
    parser.add_argument(
        "--native-grid", action="store_true", help="Group all native Large quantiles."
    )
    args = parser.parse_args()
    main(args.large or args.native_grid, args.native_grid)
