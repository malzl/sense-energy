"""Parse the Public Sector Decarbonisation Scheme (PSDS) project lists into one NHS project table.

Sources (downloaded 2026-12-09 from the gov.uk content API into
``code/data/external/psds/``; untrusted, so run this script with ``python -I`` and pass the
folders as arguments):

* grant recipients, phases 3a, 3b, 3c and 4 (HTML tables: recipient, grant value, sector,
  asterisks for the delivery length);
* grant recipients, phases 1 and 2 (PDF lists);
* project summaries, phases 1 to 4 (one paragraph for each recipient, naming measures and
  often the buildings).

Only NHS recipients are kept. For each recipient and phase the summary text gives the
measures (heat pump, LED lighting, solar PV, building management system, insulation or
glazing, heat network, electric boiler, CHP removal). The delivery window follows from the
phase and the asterisks (the scheme's own definitions, quoted in ``DELIVERY``).

Output: ``results/experiments/drivers/estate/psds_nhs_projects.csv`` (one row for each NHS
project) and ``psds_nhs_summaries.csv`` (one row for each NHS recipient and phase, with the
summary text).

Usage::

    python -I code/scripts/drivers/estate/psds_parse.py \
        code/data/external/psds/content_2026-12-09 code/data/external/psds/files_2026-12-09 \
        results/experiments/drivers/estate
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

PHASES = ("1", "2", "3a", "3b", "3c", "4")
#: (first funded financial year, last funded financial year) for each phase and asterisk
#: code, from the recipient pages and the June 2026 delivery data:
#: 3a: none = single-year 2022/23; * = multi-year completing 2023/24; ** = completing 2024/25.
#: 3b: none = 2023/24 only; * = planning year, funding 2024/25 only; ** = multi-year 2023/24
#: to 2024/25.
#: 3c: none = 2024/25 only; * = planning year, funding 2025/26 only; ** = multi-year 2024/25
#: to 2025/26.
#: 4: none = single-year 2025/26; * = planning year, funding 2026/27 and/or 2027/28;
#: ** = multi-year from 2025/26 (end not stated; 2026/27 assumed).
#: Phases 1 and 2: funding in 2020/21 and 2021/22.
DELIVERY = {
    ("1", ""): (2020, 2021),
    ("2", ""): (2021, 2021),
    ("3a", ""): (2022, 2022),
    ("3a", "*"): (2022, 2023),
    ("3a", "**"): (2022, 2024),
    ("3b", ""): (2023, 2023),
    ("3b", "*"): (2024, 2024),
    ("3b", "**"): (2023, 2024),
    ("3c", ""): (2024, 2024),
    ("3c", "*"): (2025, 2025),
    ("3c", "**"): (2024, 2025),
    ("4", ""): (2025, 2025),
    ("4", "*"): (2026, 2027),
    ("4", "**"): (2025, 2026),
}
MEASURES = {
    "heat_pump": r"heat pump",
    "led": r"\bLED\b|light[- ]emitting|lighting",
    "solar_pv": r"solar|photovoltaic|\bPV\b",
    "bms": r"(building|energy) (energy )?management system|\bBMS\b|\bBEMS\b",
    "insulation": r"insulat|glazing|draught",
    "heat_network": r"heat(ing)? network|district heat",
    "electric_boiler": r"electric boiler",
    "chp_removal": r"(CHP|combined heat and power)",
}
SECTOR_NHS = re.compile(r"^NHS", re.I)


def _text(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).replace(" ", " ").strip()


def norm(name: str) -> str:
    """Normalised organisation name for matching."""
    s = name.split(",")[0].split(":")[0].lower().replace("&", "and").replace("’", "'")
    s = re.sub(r"\bnhs\b|\bfoundation\b|\btrust\b|\bthe\b|[^a-z ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def recipients_html(path: Path, phase: str) -> list[dict]:
    body = json.loads(path.read_text())["details"]["body"]
    rows, region = [], None
    for m in re.finditer(r"<h[23][^>]*>(.*?)</h[23]>|<tr>(.*?)</tr>", body, re.S):
        if m.group(1) is not None:
            region = _text(m.group(1))
            continue
        cells = [_text(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", m.group(2), re.S)]
        money = [c for c in cells if c.startswith("£")]
        if not money or len(cells) < 3 or "total" in cells[0].lower():
            continue
        stars = next((c for c in cells if re.fullmatch(r"\*+", c)), "")
        names = [c for c in cells if c and not c.startswith("£") and not re.fullmatch(r"\*+", c)]
        recipient, sector = names[0], names[-1] if len(names) > 1 else ""
        rows.append(
            {
                "phase": phase,
                "region": region,
                "recipient": recipient,
                "sector": sector,
                "stars": stars,
                "grant_gbp": float(re.sub(r"[^\d.]", "", money[0])),
            }
        )
    return rows


def recipients_pdf(path: Path, phase: str) -> list[dict]:
    import pypdf

    text = "\n".join(p.extract_text() for p in pypdf.PdfReader(str(path)).pages)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    rows, buf = [], ""
    for ln in lines:
        m = re.search(r"^(.*?)£\s?([\d,]+)\s+(.*)$", ln)
        if m:
            name = (buf + " " + m.group(1)).strip()
            buf = ""
            if "TOTAL" in name.upper():
                continue
            rows.append(
                {
                    "phase": phase,
                    "region": None,
                    "recipient": name,
                    "sector": m.group(3).strip(),
                    "stars": "",
                    "grant_gbp": float(m.group(2).replace(",", "")),
                }
            )
        elif ln.isupper() or ln.startswith(("Grant recipient", "PUBLIC SECTOR")):
            buf = ""
        else:
            buf = (buf + " " + ln).strip() if not re.match(r"^\d+\s*$", ln) else buf
            buf = buf[-160:]
    return rows


def summaries(path: Path, phase: str) -> list[dict]:
    body = json.loads(path.read_text())["details"]["body"]
    out, current = [], None
    pat = r"<h3[^>]*>(.*?)</h3>|<p>\s*<strong>(.*?)</strong>\s*</p>|<p>(.*?)</p>"
    for m in re.finditer(pat, body, re.S):
        head = m.group(1) or m.group(2)
        if head is not None:
            current = {"phase": phase, "recipient": _text(head), "text": ""}
            out.append(current)
        elif current is not None:
            current["text"] = (current["text"] + " " + _text(m.group(3))).strip()
    return out


def measures(text: str) -> dict:
    flags = {k: bool(re.search(v, text, re.I)) for k, v in MEASURES.items()}
    # A CHP mention counts as removal only next to a removal verb.
    flags["chp_removal"] = bool(
        re.search(
            r"(remov|replac|decommission|switch(ed)? off)[^.]{0,80}(CHP|combined heat and power)"
            r"|(CHP|combined heat and power)[^.]{0,80}(remov|replac|decommission)",
            text,
            re.I,
        )
    )
    return flags


def main(content: Path, files: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rec = []
    for p in ("3a", "3b", "3c", "4"):
        rec += recipients_html(
            content / f"att_phase-{p}-public-sector-decarbonisation-scheme-grant-recipients.json", p
        )
    rec += recipients_pdf(files / "psds-phase-1-grant-recipients.pdf", "1")
    rec += recipients_pdf(files / "psds-phase-2-grant-recipients.pdf", "2")
    rec = pd.DataFrame(rec)
    nhs = rec[rec["sector"].str.match(SECTOR_NHS) | rec["recipient"].str.contains(r"\bNHS\b")]
    nhs = nhs.copy()
    nhs["key"] = nhs["recipient"].map(norm)
    summ = []
    for p in PHASES:
        summ += summaries(
            content / f"att_phase-{p}-public-sector-decarbonisation-scheme-project-summaries.json",
            p,
        )
    summ = pd.DataFrame(summ)
    summ = summ[summ["recipient"].str.contains(r"\bNHS\b") | summ["text"].str.contains(r"\bNHS\b")]
    summ = summ[summ["recipient"].str.contains(r"\bNHS\b|Trust", regex=True)].copy()
    summ["key"] = summ["recipient"].map(norm)
    summ = summ.groupby(["phase", "key"], as_index=False).agg(
        recipient=("recipient", "first"), text=("text", " ".join)
    )
    flags = pd.DataFrame([measures(t) for t in summ["text"]], index=summ.index)
    summ = pd.concat([summ, flags], axis=1)
    proj = nhs.merge(
        summ.drop(columns="recipient"), on=["phase", "key"], how="left", validate="m:1"
    )
    proj["has_summary"] = proj["text"].notna()
    for k in MEASURES:
        proj[k] = proj[k].astype("boolean").fillna(False).astype(bool)
    win = proj.apply(lambda r: DELIVERY[(r["phase"], r["stars"])], axis=1)
    proj["fy_first"] = [w[0] for w in win]
    proj["fy_last"] = [w[1] for w in win]
    # works assumed complete by the end of the last funded financial year (31 March)
    proj["complete_by"] = pd.to_datetime((proj["fy_last"] + 1).astype(str) + "-04-01")
    proj["works_from"] = pd.to_datetime(proj["fy_first"].astype(str) + "-04-01")
    proj = proj.drop(columns="text")
    proj.to_csv(out / "psds_nhs_projects.csv", index=False)
    summ.to_csv(out / "psds_nhs_summaries.csv", index=False)
    print(
        "recipients",
        len(rec),
        "NHS projects",
        len(proj),
        "with summary",
        int(proj["has_summary"].sum()),
        proj.groupby("phase").size().to_dict(),
    )
    print(proj.groupby("phase")[list(MEASURES)].sum().to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
