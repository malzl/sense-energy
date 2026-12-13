"""Archive UKHSA release-specific DataMart tables and align them to electricity forecast issues."""

import argparse
import hashlib
import io
import re
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
from lxml import etree

from sense_energy.config import DATA_DIR

ARCHIVE = DATA_DIR / "external/ukhsa_weekly"
INDEX = "https://www.gov.uk/api/content/government/statistics/national-flu-and-covid-19-surveillance-reports-{}-to-{}-season"
DATE = r"\b(\d{1,2}\s+[A-Za-z]+\s+20\d{2})\b"
VIRUSES = ["flu", "covid", "rsv"]


def fetch():
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    records = []
    for year in range(2022, 2026):
        res = requests.get(INDEX.format(year, year + 1), timeout=30)
        if res.status_code == 404 and year == 2022:
            continue
        res.raise_for_status()
        details = res.json()["details"]
        for item in details["attachments"]:
            title = item["title"].lower()
            url = item.get("url", "")
            if not url.lower().endswith(".ods") or "vaccin" in (url + title).lower():
                continue
            match = re.search(DATE, title)
            if match:
                day = pd.Timestamp(match[1])
            else:
                short = re.search(r"\b(\d{1,2}\s+[A-Za-z]+)\s*\(week", title)
                year_in_file = re.search(r"20(?:2[3-6])", item["filename"])
                if not short or not year_in_file:
                    continue
                day = pd.Timestamp(short[1] + " " + year_in_file[0])
            if not pd.Timestamp("2023-05-01") <= day <= pd.Timestamp("2026-05-07"):
                continue
            # A replaced asset can only be used after upload. Use the later date,
            # including any December-holiday release rescheduling in the change log.
            asset = re.search(r"/media/([a-f0-9]{24})/", url)
            if not asset:
                continue
            created = (
                pd.Timestamp(int(asset[1][:8], 16), unit="s", tz="UTC")
                .tz_convert("Europe/London")
                .tz_localize(None)
            )
            if created.normalize() > day + pd.Timedelta(days=2):
                continue  # historical release no longer available as originally issued
            available = max(day, created.normalize()) + pd.Timedelta(days=1)
            wk = re.search(r"week\s+(\d+)", title)
            if wk:
                updates = [
                    pd.Timestamp(z["public_timestamp"])
                    .tz_convert("Europe/London")
                    .tz_localize(None)
                    for z in details["change_history"]
                    if re.search(r"added (?:the )?week " + wk[1] + r"\b", z["note"], re.I)
                ]
                nearby = [u for u in updates if abs((u.normalize() - day).days) <= 7]
                if nearby:
                    available = max(available, min(nearby).normalize() + pd.Timedelta(days=1))
            records.append(
                dict(release=day, available=available, url=url, filename=asset[1] + ".ods")
            )

    def get(row):
        file = ARCHIVE / row["filename"]
        if not file.exists():
            r = requests.get(row["url"], timeout=45)
            r.raise_for_status()
            if not r.content.startswith(b"PK"):
                raise ValueError(row["url"])
            file.write_bytes(r.content)
        return hashlib.sha256(file.read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=5) as pool:
        for record, digest in zip(records, pool.map(get, records), strict=True):
            record["sha256"] = digest
    pd.DataFrame(records).to_csv(ARCHIVE / "manifest.csv", index=False)


def extract():
    records = []
    for rel in pd.read_csv(
        ARCHIVE / "manifest.csv", parse_dates=["release", "available"]
    ).itertuples():
        data = (ARCHIVE / rel.filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == rel.sha256
        with ZipFile(io.BytesIO(data)) as archive:
            root = etree.fromstring(archive.read("content.xml"))
        ns = root.nsmap
        for tab in root.findall(".//table:table", ns):
            rows = tab.findall("table:table-row", ns)
            if not rows:
                continue

            def values(row, ns=ns):
                cols = []
                for cell in row.findall("table:table-cell", ns):
                    repeat = int(cell.get("{" + ns["table"] + "}number-columns-repeated", "1"))
                    cols.extend(["".join(cell.itertext()).strip()] * min(repeat, 64))
                return cols

            labels = [" ".join(values(r)).strip().lower() for r in rows[:4]]
            title = next((v for v in labels if "positiv" in v and "week" in v), "")
            regional = "region" in title and ("datamart" in title or "by regions, england" in title)
            national = (
                "datamart" in title
                and "respiratory viruses" in title
                and not re.search(r"\bage\b", title)
            )
            if not (regional or national):
                continue
            header_idx = next(
                (
                    i
                    for i, row in enumerate(rows[:12])
                    if "week number" in [v.lower() for v in values(row)]
                ),
                None,
            )
            if header_idx is None:
                continue
            header = values(rows[header_idx])
            names = [v.lower() for v in header]
            week_idx = names.index("week number")
            date_idx = names.index("date") if "date" in names else None
            week_in_report = re.search(r"up to week\s+(\d+)", " ".join(labels))
            if date_idx is None and not week_in_report:
                continue
            records_this = []
            for row in rows[header_idx + 1 :]:
                v = values(row)
                if len(v) <= week_idx or not v[week_idx].isdigit():
                    continue
                if date_idx is None:
                    if int(v[week_idx]) != int(week_in_report[1]):
                        continue
                    week_candidates = pd.date_range(
                        rel.release - pd.Timedelta(days=21), rel.release, freq="W-MON"
                    )
                    weeks = [d for d in week_candidates if d.isocalendar().week == int(v[week_idx])]
                    if not weeks:
                        continue
                    obs = weeks[0]
                    records_this = []
                else:
                    obs = pd.to_datetime(
                        v[date_idx],
                        format="mixed",
                        dayfirst=not bool(re.match(r"^20\d\d-", v[date_idx])),
                    )
                if obs > rel.release or (rel.release - obs).days > 21:
                    continue
                for key, value in zip(header[week_idx + 1 :], v[week_idx + 1 :], strict=False):
                    if regional:
                        virus = next(
                            (
                                x
                                for x, pat in zip(
                                    VIRUSES, ["influenza", "sars-cov-2", "rsv"], strict=True
                                )
                                if pat in title
                            ),
                            None,
                        )
                        region = key.strip().replace("andEast", "and East")
                        if region not in [
                            "London",
                            "Midlands and East of England",
                            "North of England",
                            "South of England",
                        ]:
                            continue
                    else:
                        virus = next(
                            (
                                x
                                for x, pat in zip(
                                    VIRUSES, ["influenza", "sars-cov-2", "rsv"], strict=True
                                )
                                if re.search(r"\b" + pat + r"\b", key.lower())
                            ),
                            None,
                        )
                        region = "England"
                    val = pd.to_numeric(value.replace("%", ""), errors="coerce")
                    if virus and np.isfinite(val) and 0 <= val <= 100:
                        records_this.append((rel.release, rel.available, obs, region, virus, val))
            if records_this:
                latest = max(r[2] for r in records_this)
                records.extend(r for r in records_this if r[2] == latest)
    d = pd.DataFrame(
        records, columns=["release", "available", "week_start", "region", "virus", "positivity"]
    )
    d = d.drop_duplicates()
    if d.duplicated(["release", "region", "virus"]).any():
        raise ValueError(
            d[d.duplicated(["release", "region", "virus"], keep=False)]
            .head(35)
            .to_string(index=False)
        )
    d.sort_values(["release", "region", "virus"]).to_parquet(
        ARCHIVE / "vintages.parquet", index=False
    )
    print(d.groupby(["region", "virus"]).release.nunique().to_string(), flush=True)


def covariates(k):
    table = pd.read_parquet(ARCHIVE / "vintages.parquet")
    geo = pd.read_parquet(DATA_DIR / "geo/sites_geo.parquet").set_index("site_code")
    areas = {
        "North West": "North of England",
        "North East": "North of England",
        "Yorkshire and The Humber": "North of England",
        "East Midlands": "Midlands and East of England",
        "West Midlands": "Midlands and East of England",
        "East of England": "Midlands and East of England",
        "South East": "South of England",
        "South West": "South of England",
        "London": "London",
    }
    sites = k.site.map(geo.region_ons).map(areas)
    out = {}
    issue = k.issue.dt.tz_convert("Europe/London").dt.tz_localize(None)
    for regional in [False, True]:
        for virus in VIRUSES:
            values = np.full(len(k), np.nan)
            changes = np.full(len(k), np.nan)
            regions = sites if regional else pd.Series("England", index=k.index)
            for region in regions.dropna().unique():
                v = table[(table.region == region) & (table.virus == virus)].sort_values(
                    ["available", "week_start"]
                )
                if v.empty:
                    continue
                # This lookup sees only earlier releases. Difference two distinct weeks.
                changes_by_release = []
                for i, current in enumerate(v.itertuples()):
                    past = v.iloc[:i]
                    prev = past[
                        (past.week_start < current.week_start)
                        & (past.available <= current.available)
                    ].tail(1)
                    gap = (current.week_start - prev.week_start.iloc[0]).days if len(prev) else 0
                    changes_by_release.append(
                        7 * (current.positivity - prev.positivity.iloc[0]) / gap
                        if 7 <= gap <= 21
                        else np.nan
                    )
                v = v.assign(change=changes_by_release)
                ix = np.flatnonzero(regions.eq(region))
                matched = pd.merge_asof(
                    pd.DataFrame({"issue": issue.iloc[ix].to_numpy()}),
                    v,
                    left_on="issue",
                    right_on="available",
                    direction="backward",
                )
                valid = (matched.issue - matched.week_start).dt.days.between(0, 27)
                values[ix] = matched.positivity.where(valid)
                changes[ix] = matched.change.where(valid)
            key = ("regional_" if regional else "national_") + virus
            out[key] = values
            out["change_" + key] = changes
    return pd.DataFrame(out, index=k.index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    if parser.parse_args().fetch:
        fetch()
    extract()
