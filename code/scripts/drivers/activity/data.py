"""Parse the downloaded hospital activity files into interim tables (trust = ODS code).

Sources (all public, downloaded whole into their own folders under external/, read here only):

  uec_sitrep/      Winter UEC daily sitrep time series, four winters (Nov to Mar/Apr),
                   provider rows x daily columns: G&A beds (core, escalation, occupied),
                   critical care, flu and norovirus (D&V) closures, long-stay patients.
  beds_sitrep/     Year-round G&A and critical care beds sitrep, one file per month. These hold
                   MONTHLY AVERAGES per trust (not daily rows), Dec 2022 to May 2026.
  dm01/            DM01 diagnostics full extracts, provider x commissioner x test, monthly.
  kh03_quarterly/  KH03 overnight beds by sector and trust, Q1 2024-25 to Q4 2025-26.

Outputs in interim/:
  uec_sitrep_daily.parquet       ods_code, date, measure, value (long)
  beds_sitrep_monthly.parquet    ods_code, month, measure, value (long)
  dm01_monthly.parquet           ods_code, month, test, activity (Total Activity, all commissioners)
  kh03_quarterly_2024_26.parquet ods_code, quarter_end, sector, available, occupied

Run with ``python -I`` (the inputs are untrusted downloads).
"""

import re
import zipfile

import numpy as np
import pandas as pd

from sense_energy.config import EXTERNAL_DIR, INTERIM_DIR

CODE = re.compile(r"^[A-Z0-9]{3,5}$")


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(v).strip()


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ------------------------------------------------------------------------------------------
# Winter daily sitrep
# ------------------------------------------------------------------------------------------

SHEET_TAG = {
    "Total G&A beds": "ga",
    "Total G&A Core Esc beds": "ga_coreesc",
    "Adult G&A beds": "adult_ga",
    "Adult G&A Core Esc beds": "adult_coreesc",
    "Adult critical care": "adult_cc",
    "Flu": "flu",
    "Adult D&V, Norovirus": "adult_dv",
    "Paediatric D&V, Norovirus": "paed_dv",
    "Beds Occ by long stay patients": "longstay",
    "RSV": "rsv",
}


def _measure_tag(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_winter_sitrep() -> pd.DataFrame:
    frames = []
    for path in sorted((EXTERNAL_DIR / "uec_sitrep").glob("*.xlsx")):
        book = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
        for sheet, tag in SHEET_TAG.items():
            if sheet not in book:
                continue
            raw = book[sheet]
            hdr = next(i for i in range(len(raw)) if _clean(raw.iloc[i, 3]) == "Code")
            dates = pd.to_datetime(raw.iloc[hdr - 1].ffill(), errors="coerce")
            names = raw.iloc[hdr].map(_clean)
            body = raw.iloc[hdr + 1 :]
            body = body[body.iloc[:, 3].map(_clean).str.match(CODE)]
            cols = [j for j in range(5, raw.shape[1]) if pd.notna(dates.iloc[j]) and names.iloc[j]]
            long = body.iloc[:, [3, *cols]].melt(id_vars=body.columns[3], var_name="col")
            long.columns = ["ods_code", "col", "value"]
            long["date"] = long.col.map(dates)
            long["measure"] = tag + ":" + long.col.map(names).map(_measure_tag)
            long["value"] = long.value.map(_num)
            long["source"] = path.name
            frames.append(long.drop(columns="col"))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["date"])
    out["ods_code"] = out.ods_code.map(_clean)
    out = out.drop_duplicates(["ods_code", "date", "measure"], keep="last")
    out.to_parquet(INTERIM_DIR / "uec_sitrep_daily.parquet", index=False)
    print(
        f"winter sitrep: {out.ods_code.nunique()} providers, {out.date.nunique()} days, "
        f"{out.measure.nunique()} measures"
    )
    return out


# ------------------------------------------------------------------------------------------
# Year-round monthly beds sitrep
# ------------------------------------------------------------------------------------------

MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ]
    )
}


def _month_of(name: str) -> pd.Timestamp:
    m = re.search(r"(20\d\d)(\d\d)-([A-Za-z]+)-(20\d\d)", name)
    return pd.Timestamp(int(m[4]), MONTHS[m[3].title()], 1)


def _beds_xlsx(path) -> pd.DataFrame:
    book = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    sheet = next(s for s in book if "all acute" in s.lower())
    raw = book[sheet]
    measure_row = next(
        i
        for i in range(len(raw))
        if any(_clean(v) == "G&A beds available" for v in raw.iloc[i].tolist())
    )
    names = raw.iloc[measure_row].map(_clean)
    rows = []
    code_col, in_trust = 3, True  # 2022-23 files have no block headers: codes in column 3
    for i in range(measure_row + 1, len(raw)):
        cells = [_clean(v) for v in raw.iloc[i].tolist()]
        labels = [c.lower() for c in cells]
        if "code" in labels or "org code" in labels or "trust code" in labels:
            code_col = next(
                j for j, c in enumerate(labels) if c in ("code", "org code", "trust code")
            )
            in_trust = True
            continue
        if "icb code" in labels:
            in_trust = False
            continue
        if in_trust and CODE.match(cells[code_col] or "-") and not cells[code_col].startswith("Q"):
            for j, n in enumerate(names):
                if n and j != code_col:
                    rows.append((cells[code_col], _measure_tag(n), _num(raw.iloc[i, j])))
    return pd.DataFrame(rows, columns=["ods_code", "measure", "value"])


def _beds_csv(path) -> pd.DataFrame:
    f = pd.read_csv(path, dtype=str, encoding="latin-1")
    f = f[f.Level.eq("Provider")]
    return pd.DataFrame(
        {
            "ods_code": f["Org Code"].str.strip(),
            "measure": f.Metric.map(_measure_tag),
            "value": pd.to_numeric(f.Value, errors="coerce"),
        }
    )


def parse_beds_monthly() -> pd.DataFrame:
    frames = []
    for path in sorted((EXTERNAL_DIR / "beds_sitrep").iterdir()):
        part = _beds_xlsx(path) if path.suffix == ".xlsx" else _beds_csv(path)
        part["month"] = _month_of(path.name)
        part["source"] = path.name
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["ods_code", "month", "measure"], keep="last")
    out.to_parquet(INTERIM_DIR / "beds_sitrep_monthly.parquet", index=False)
    print(
        f"beds monthly: {out.ods_code.nunique()} trusts, {out.month.nunique()} months "
        f"({out.month.min():%Y-%m} to {out.month.max():%Y-%m})"
    )
    return out


# ------------------------------------------------------------------------------------------
# DM01 diagnostics
# ------------------------------------------------------------------------------------------


def parse_dm01() -> pd.DataFrame:
    frames = []
    for path in sorted((EXTERNAL_DIR / "dm01").glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            with z.open(name) as fh:
                f = pd.read_csv(
                    fh,
                    usecols=["Period", "Provider Org Code", "Diagnostic Tests", "Total Activity"],
                    dtype=str,
                    encoding="latin-1",
                )
        f["Total Activity"] = pd.to_numeric(f["Total Activity"], errors="coerce")
        g = f.groupby(["Period", "Provider Org Code", "Diagnostic Tests"], as_index=False)[
            "Total Activity"
        ].sum()
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    out.columns = ["period", "ods_code", "test", "activity"]
    label = out.period.str.replace("DM01-", "", regex=False).str.title()
    out["month"] = pd.to_datetime(label, format="%B-%Y")
    out = out.drop(columns="period")
    out.to_parquet(INTERIM_DIR / "dm01_monthly.parquet", index=False)
    print(
        f"DM01: {out.ods_code.nunique()} providers, {out.month.nunique()} months, "
        f"tests {sorted(out.test.unique())[:6]}..."
    )
    return out


# ------------------------------------------------------------------------------------------
# KH03 quarters
# ------------------------------------------------------------------------------------------

QUARTER_END = {"June": 6, "September": 9, "December": 12, "March": 3}


def parse_kh03() -> pd.DataFrame:
    frames = []
    for path in sorted((EXTERNAL_DIR / "kh03_quarterly").glob("*.xlsx")):
        raw = pd.read_excel(path, sheet_name="NHS Trust by Sector", header=None, dtype=object)
        hdr = next(i for i in range(len(raw)) if _clean(raw.iloc[i, 4]) == "Org Code")
        top = raw.iloc[hdr - 1].ffill().map(_clean)
        names = raw.iloc[hdr].map(_clean)
        body = raw.iloc[hdr + 1 :]
        body = body[body.iloc[:, 4].map(_clean).str.match(CODE)]
        year, end = _clean(body.iloc[0, 1]), _clean(body.iloc[0, 2])
        first = int(year[:4])
        month = QUARTER_END[end]
        quarter_end = pd.Timestamp(first + (month <= 3), month, 1) + pd.offsets.MonthEnd(0)
        for sector in ("General & Acute", "Total"):
            avail = next(
                j for j in range(len(names)) if names[j] == sector and top[j] == "Available"
            )
            occ = next(j for j in range(len(names)) if names[j] == sector and top[j] == "Occupied")
            frames.append(
                pd.DataFrame(
                    {
                        "ods_code": body.iloc[:, 4].map(_clean).to_numpy(),
                        "quarter_end": quarter_end,
                        "sector": sector,
                        "available": body.iloc[:, avail].map(_num).to_numpy(),
                        "occupied": body.iloc[:, occ].map(_num).to_numpy(),
                        "source": path.name,
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["ods_code", "quarter_end", "sector"], keep="last")
    out.to_parquet(INTERIM_DIR / "kh03_quarterly_2024_26.parquet", index=False)
    print(
        f"KH03: {out.ods_code.nunique()} trusts, quarters {sorted(out.quarter_end.dt.date.unique())}"
    )
    return out


if __name__ == "__main__":
    import sys

    jobs = {
        "winter": parse_winter_sitrep,
        "beds": parse_beds_monthly,
        "dm01": parse_dm01,
        "kh03": parse_kh03,
    }
    for name in sys.argv[1:] or list(jobs):
        jobs[name]()
