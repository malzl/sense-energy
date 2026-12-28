"""Audit the local ERIC, SENSE and building-certificate coverage of the clinical cohort.

Run from any working directory with the project's Python environment. The joins never
leave memory. All written summaries are counts of sites or coarse group diagnostics.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
INTERIM = ROOT / "code/data/interim"
EXTERNAL = ROOT / "code/data/external"
PANEL = ROOT / "results/experiments/hospital_forecast_v2"
DEST = ROOT / "results/experiments/clinical_review/profiles"
RELEASE = {"2023_24": "2024-12-19", "2024_25": "2025-10-16", "2025_26": "2026-10-15"}
ERIC_BASE = "https://digital.nhs.uk/data-and-information/publications/statistical/estates-returns-information-collection/summary-page-and-dataset-for-eric-"
# Snapshot at estimation end, before the first archived 14-day / one-day test
# issues respectively, and at record end for a retrospective coverage check.
CUTOFFS = ("2025-03-30", "2025-05-17", "2025-05-30", "2026-05-08")
CHP = "Fossil-fuel led CHP units operated on site (No.)"
POWER = "Electrical energy output of CHP system/s (kWh)"
PLAN = "Heat decarbonisation plan (Select)"
RATING_HEADER = re.compile(
    r"efficien|\brating\b|\bEPC\b|\bDEC\b|energy performance|certificate", re.I
)


def postcode(series):
    return series.astype("string").str.upper().str.replace(r"\s+", "", regex=True)


def roster():
    r = pd.read_csv(PANEL / "roster.csv").set_index("site", verify_integrity=True)
    s = pd.read_parquet(INTERIM / "sites.parquet").set_index("site_code", verify_integrity=True)
    assert len(r) == 77 and r.index.isin(s.index).all()
    assert r.trust.eq(s.organisation_name.reindex(r.index)).all()
    pc = postcode(s.postcode).dropna()
    pc = pc.loc[pc.str.len().gt(0)]
    r["postcode"] = pc.reindex(r.index)
    r["unique_pc"] = r.postcode.isin(pc[~pc.duplicated(keep=False)])
    r["sense_area"] = s.site_gross_internal_area.reindex(r.index)
    r["group"] = np.select(
        [r.acute, r.inpatient], ["acute", "other_inpatient"], default="other_clinical"
    )
    return r


def source(year, kind):
    d = EXTERNAL / ("eric" if year == "2023_24" else "eric_" + year)
    (csv,) = [p for p in d.glob("*.csv") if kind in p.name.lower()]
    raw = pd.read_csv(
        csv,
        dtype="string",
        keep_default_na=False,
        header=int(year == "2025_26"),
        encoding="utf-8" if year == "2023_24" else "latin-1",
        nrows=0 if kind == "trust" else None,
    )
    raw.columns = [re.sub(r"\s+", " ", c.replace("Â", "")).strip() for c in raw.columns]
    return raw


def load_eric(year, r):
    raw = source(year, "site")
    fields = {
        "site_rating_or_efficiency_headers": [c for c in raw if RATING_HEADER.search(c)],
        "trust_rating_or_efficiency_headers": [
            c for c in source(year, "trust") if RATING_HEADER.search(c)
        ],
        "release": RELEASE[year],
        "source": ERIC_BASE + year.replace("_", "-"),
    }
    raw["Site Code"] = raw["Site Code"].str.strip()
    raw = (
        raw.loc[raw["Site Code"].isin(r.index)]
        .set_index("Site Code", verify_integrity=True)
        .reindex(r.index)
    )
    e = pd.read_parquet(INTERIM / f"eric_{year}_site.parquet")
    e = (
        e.loc[e.site_code.isin(r.index)]
        .set_index("site_code", verify_integrity=True)
        .reindex(r.index)
    )
    e["present"] = raw["Trust Code"].notna()
    # Site codes were matched directly and every linked postcode corroborates the join.
    assert e.present.eq(e.trust_code.notna()).all()
    assert postcode(e.postcode).eq(r.postcode).fillna(False).eq(e.present).all()
    assert postcode(raw["Post Code"]).eq(r.postcode).fillna(False).eq(e.present).all()
    for col, name in [
        ("Gross internal floor area (m²)", "gia_m2"),
        (CHP, "chp_units"),
        ("LED lighting coverage (%)", "led_pct"),
        (POWER, "chp_elec_output_kwh"),
        ("Solar electricity generated (kWh)", "solar_generated_kwh"),
        ("Heat pumps installed on site (No.)", "heat_pumps"),
    ]:
        if col == POWER and year == "2023_24":
            assert col not in raw
            continue
        x = pd.to_numeric(raw[col].str.replace(",", "", regex=False), errors="coerce")
        np.testing.assert_allclose(
            x.to_numpy(dtype=float, na_value=np.nan), e[name], equal_nan=True
        )
    e["chp_na"] = raw[CHP].eq("Not Applicable").fillna(False)
    e["plan"] = raw[PLAN].where(raw[PLAN].isin(["Yes", "No"]))
    assert (e.chp_na | e.chp_units.notna()).eq(e.present).all()
    assert e.chp_units.dropna().ge(0).all() and e.led_pct.dropna().between(0, 100).all()
    if year == "2025_26":
        # Do not expand apparently rounded values printed in scientific notation.
        digits = raw.UPRN.str.fullmatch(r"[1-9]\d{0,11}").fillna(False)
        e["uprn"] = raw.UPRN.where(digits)
        fields["integer_uprn"] = int(digits.sum())
        fields["exponent_notation_uprn_excluded"] = int(raw.UPRN.str.contains(r"[Ee][+-]\d").sum())
    return fields, e


def eric_counts(e, year, group):
    output = e.get("chp_elec_output_kwh")
    return dict(
        year=year.replace("_", "/"),
        release=RELEASE[year],
        group=group,
        sites=len(e),
        matched=e.present.sum(),
        no_record=(~e.present).sum(),
        area_positive=e.gia_m2.gt(0).sum(),
        units_positive=e.chp_units.gt(0).sum(),
        units_zero=e.chp_units.eq(0).sum(),
        units_not_applicable=e.chp_na.sum(),
        units_unknown=e.chp_units.isna().sum(),
        output_reported=None if output is None else output.count(),
        output_positive=None if output is None else output.gt(0).sum(),
        output_zero=None if output is None else output.eq(0).sum(),
        led_pct_reported=e.led_pct.count(),
        heat_pumps_reported=e.heat_pumps.count(),
        heat_pumps_positive=e.heat_pumps.gt(0).sum(),
        solar_reported=e.solar_generated_kwh.count(),
        solar_positive=e.solar_generated_kwh.gt(0).sum(),
        decarbonisation_plan_reported=e.plan.count(),
        decarbonisation_plan_yes=e.plan.eq("Yes").sum(),
    )


def certificate_counts(r, kind, cutoff, certs):
    when = pd.Timestamp(cutoff)
    date = certs.nominated_date.fillna(certs.registration_date)
    # A certificate with a future nomination, registration, or expired validity
    # cannot characterise the building at this cut date.
    c = certs.loc[
        certs.registration_date.le(when)
        & certs.valid_until.ge(when)
        & date.le(when)
        & certs.postcode_norm.isin(r.postcode)
    ].copy()
    c["date"] = date.reindex(c.index)
    c["building"] = c.uprn.fillna(
        "ADDR:" + c.address_line_1.str.upper().str.strip().str.replace(r"\s+", " ", regex=True)
    )
    c = c.dropna(subset=["building"]).sort_values(
        ["date", "registration_date", "certificate_number"]
    )
    c = c.drop_duplicates(["postcode_norm", "building"], keep="last")
    rating = "operational_rating" if kind == "dec" else "asset_rating"
    c = c.loc[c[rating].notna() & c[rating].ne(9999)].copy()
    # For site-level attribution, even a unique postcode can include a different
    # building at the address. These are counts of potential linkages only.
    counts = c.groupby("postcode_norm").size()
    hit = r.postcode.isin(counts.index)
    single = r.postcode.map(counts).eq(1) & r.unique_pc
    med = c.property_type.str.contains(r"hospital|clinic|health|medical", na=False, case=False)
    health = r.postcode.isin(c.loc[med, "postcode_norm"])
    matched = r.reset_index().merge(
        c.dropna(subset=["uprn"]),
        how="inner",
        left_on=["postcode", "uprn"],
        right_on=["postcode_norm", "uprn"],
        validate="many_to_one",
    )
    result = dict(
        snapshot=cutoff,
        kind=kind.upper(),
        rating=rating,
        sites=len(r),
        sites_with_rating_at_postcode=hit.sum(),
        postcodes_with_rating=r.postcode[hit].nunique(),
        matched_postcodes_shared_sites=(hit & ~r.unique_pc).sum(),
        matched_sites_multiple_buildings=r.postcode.map(counts).gt(1).sum(),
        unique_postcode_one_building=single.sum(),
        sites_health_keyword_at_postcode=health.sum(),
        unique_postcode_one_health_building=(single & health).sum(),
        retrospective_integer_uprn_and_postcode=len(matched),
    )
    if kind == "dec":
        assert c[rating].ge(0).all()
        c["band"] = pd.cut(c[rating], [-np.inf, 75, 100, np.inf], labels=["A_C", "D", "E_G"])
        grouped = c.groupby("postcode_norm").band
        labels = grouped.first().astype("string").where(grouped.nunique().eq(1), "mixed")
        for group in ("A_C", "D", "E_G", "mixed"):
            result["sites_dec_" + group] = r.postcode.map(labels).eq(group).sum()
        assert sum(result["sites_dec_" + key] for key in ("A_C", "D", "E_G", "mixed")) == hit.sum()
    return result


def audit():
    r = roster()
    rows = []
    sources = {}
    years = {}
    for year in RELEASE:
        fields, e = load_eric(year, r)
        sources[year] = fields
        years[year] = e
        rows.append(eric_counts(e, year, "all"))
        for group, idx in r.groupby("group").groups.items():
            rows.append(eric_counts(e.loc[idx], year, group))
    a, b, c = years.values()
    assert a.chp_units.gt(0).eq(r.chp).all()
    area = pd.DataFrame({yr: e.gia_m2 for yr, e in years.items()})
    shared = r.sense_area.gt(0) & a.gia_m2.gt(0)
    assert (a.gia_m2[shared] == r.sense_area[shared]).all()
    counts = dict(
        sites=len(r),
        site_postcodes=r.postcode.nunique(),
        shared_with_another_sense_site=(~r.unique_pc).sum(),
        area_all_three_years=area.gt(0).all(axis=1).sum(),
        area_any_eric_year=area.gt(0).any(axis=1).sum(),
        area_sense=r.sense_area.gt(0).sum(),
        area_sense_agrees_with_2023_24=shared.sum(),
        area_any_eric_or_sense=(area.gt(0).any(axis=1) | r.sense_area.gt(0)).sum(),
        area_changed_23_to_25=(a.gia_m2.gt(0) & c.gia_m2.gt(0) & a.gia_m2.ne(c.gia_m2)).sum(),
        positive_chp_all_three_years=sum(a.chp_units.gt(0) & b.chp_units.gt(0) & c.chp_units.gt(0)),
        roster_false_chp_missing_2023_24=((~r.chp) & a.chp_units.isna()).sum(),
    )
    r["uprn"] = c.uprn
    cert = []
    for kind in ("dec", "epc"):
        df = pd.read_parquet(INTERIM / f"{kind}_certificates.parquet")
        assert df.certificate_number.is_unique
        for cutoff in CUTOFFS:
            cert.append(certificate_counts(r, kind, cutoff, df))
    DEST.mkdir(parents=True, exist_ok=True)
    for fn, data in [("coverage", rows), ("certificates", cert)]:
        pd.DataFrame(data).convert_dtypes().to_csv(DEST / f"estate_{fn}.csv", index=False)
    definitions = {
        "coverage": "Counts of clinical sites in each fiscal year, joined by site code and checked against postcode. Blank output cells mean the CHP electrical output field was absent.",
        "units_positive": "The number of sites reporting at least one fossil-fuel-led CHP unit operated on site. This field does not measure output at a specific time.",
        "units_unknown": "Sites without an ERIC return plus matched sites whose count of CHP units was marked Not Applicable. Explicit zero responses form their own category.",
        "release": "NHS England collection publication date. Issue-specific use also requires the field and the relevant file revision to have been available then.",
        "certificates": "Sites whose postcode contains a rated building with registration and nomination no later than the snapshot and validity through that date. Retain the latest such certificate per building by nominated date, falling back to registration, and exclude 9999.",
        "building": "Property identifier at the postcode, falling back to the first address line. Postcode matches do not establish which buildings are metered.",
        "unique_postcode_one_building": "One SENSE site among all 284 at that postcode and one qualifying rated building in the certificate source.",
        "health_keyword": "Property type contains hospital, clinic, health or medical. This screen can include care homes.",
        "retrospective_integer_uprn_and_postcode": "Matches on postcode and the 2025/26 ERIC property identifier printed as digits. Excludes values printed in exponent notation. These links were unavailable during the evaluation period.",
        "sites_dec": "Operational rating groups of 0–75 (A–C), 76–100 (D), and over 100 (E–G). Mixed means the rated buildings at the postcode span more than one group. EPC asset ratings remain separate.",
    }
    summary = {
        "counts": {k: int(v) for k, v in counts.items()},
        "collections": sources,
        "definitions": definitions,
        "certificate_sources": {
            "DEC_scale": "https://assets.publishing.service.gov.uk/media/5a75129ae5274a59fa717313/1355-decc-display-energy-certificate-dec.pdf",
            "EPC": "https://www.gov.uk/government/publications/energy-performance-certificates-for-the-construction-sale-and-let-of-non-dwellings--2/a-guide-to-energy-performance-certificates-for-the-construction-sale-and-let-of-non-dwellings",
        },
    }
    (DEST / "estate_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(summary["counts"])


if __name__ == "__main__":
    audit()
