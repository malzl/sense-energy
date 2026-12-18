"""Local ICML 2027 review checks. Print categories and positions only.

Run with .venv/bin/python -B code/scripts/icml_2027/anonymity.py [paper-directory].
Requires pypdf (tested on 6.18) alongside the project's Arrow and pandas packages.
Supply --terms with a private UTF-8 list (one author, affiliation, domain or
other forbidden phrase per line). Keep that list outside the review materials.
Review figures, URLs, citations and contextual clues manually even after a pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from urllib.parse import unquote, urlsplit

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[3]
ROSTER = ROOT / "results/experiments/hospital_forecast_v2/roster.csv"
# SHA-256 from the official ICML 2027 archive, independent of prior paper files.
OFFICIAL = {
    "icml2027.sty": "3a61b88dc041e0f1db75cd8ff0a8e5396979cfb88cbde684333eb1a0ae585e30",
    "icml2027.bst": "0ec3d5eb9b02efb7e0b44a32f3775882f42a743d0bdc618f34e6936309b98764",
}
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I)
PLACEHOLDER = re.compile(
    r"anon(?:ymous)?(?:\.email)?@(?:domain\.com|example\.(?:org|com|net|edu))", re.I
)
ANONYMOUS = re.compile(r"(?:anonymous(?: authors?)?|anon)", re.I)
CHECKS = {
    "local path": r"(?i)(?:file:/{1,3}|[a-z]:[\\/](?!/)|(?:^|[\s{(=])(?:~/|\.\.?/|/(?:home|users|tmp|private|var|mnt|media|root|opt|scratch|vol|data|workspace|srv|usr)/))",
    "personal link": r"(?i)orcid\.org|linkedin\.com/in/|\.github\.io\b|/[\x7e][\w-]+|scholar\.google\.\w+/citations|localhost\b|127\.0\.0\.1",
    "institutional domain": r"(?i)\b[\w.-]+\.(?:edu(?:\.\w{2})?|ac\.\w{2})\b|\b(?!www\.|england\.)[\w-]+\.nhs\.uk\b",
    "acknowledgements or grants": r"(?i)\backnowledgements?\b|\backnowledgments?\b|\bwe (?:would like to )?thank\b|\b(?:funded|supported) by (?:the )?(?:grant|[A-Z]{3,}\s+grant)|\\thanks\b",
    "named NHS organisation": r"(?i)\bNHS (?:foundation )?trust (?:at|of)\s+[a-z]|\b[\w-]+ (?:university )?hospitals? NHS (?:foundation )?trust\b",
}
URL = re.compile(r"https?://[^\s{}<>]+", re.I)


def words(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold().replace("\xad", "")
    return " ".join(re.findall(r"[^\W_]+", re.sub(r"-\s*\n\s*", "", s)))


def private_terms(terms_file: Path | None, require_raw: bool):
    """Use only identifiers. Never build the time series or read any outcomes."""
    import pyarrow.parquet as pq

    if __package__:
        from .raw_sense import RAW
    else:
        from raw_sense import RAW

    terms = set()
    if ROSTER.exists():
        with ROSTER.open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                terms.update((row["site"], row["trust"]))
    if RAW.exists():
        ids = ["site_name", "site_code", "organisation_name", "postcode", "mpxn"]
        # All five identifier fields are strings. Read codebooks, avoiding
        # repeated expansion of the same names at every half-hour.
        with pq.ParquetFile(RAW, read_dictionary=ids) as src:
            for block in src.iter_batches(batch_size=524288, columns=ids, use_threads=False):
                for col in block.columns:
                    terms.update(col.dictionary.to_pylist())
    elif require_raw:
        raise FileNotFoundError
    terms = {words(str(x)) for x in terms if x}
    terms -= {"", "na", "n a", "unknown", "not known", "none", "hospital", "nhs", "sense"}
    terms.update(
        t.replace(" ", "") for t in list(terms) if re.fullmatch(r"[a-z]{1,2}\d\w? \d[a-z]{2}", t)
    )
    if terms_file:
        terms.update(
            words(t) for t in terms_file.read_text(encoding="utf-8").splitlines() if words(t)
        )
    print(
        f"Identifier checks: roster={ROSTER.exists()} raw={RAW.exists()} extra list={bool(terms_file)}"
    )
    if not RAW.exists():
        print("WARNING raw site and meter checks unavailable")
    index = defaultdict(set)
    for term in terms:
        parts = tuple(term.split())
        if parts:
            index[parts[0]].add(parts)

    def contains(text):
        tokens = words(text).split()
        return any(
            tuple(tokens[i : i + len(parts)]) == parts
            for i, w in enumerate(tokens)
            for parts in index.get(w, ())
        )

    return contains


class Audit:
    def __init__(self, private=None):
        self.private = private
        self.issues = Counter()
        self.urls = set()

    def flag(self, where, reason):
        self.issues[where, reason] += 1

    def scan(self, text, where):
        s = unquote(unicodedata.normalize("NFKC", str(text))).replace(r"\_", "_")
        s = s.replace("\xad", "")
        if self.private and self.private(s):
            self.flag(where, "private identifier")
        if any(not PLACEHOLDER.fullmatch(m[0]) for m in EMAIL.finditer(s)):
            self.flag(where, "email")
        for reason, pattern in CHECKS.items():
            if re.search(pattern, s):
                self.flag(where, reason)
        for link in URL.findall(s):
            self.urls.add(link)
            u = urlsplit(link)
            if u.username or re.search(r"(?i)[?&](?:access_token|token|key|auth|signature)=", link):
                self.flag(where, "URL credentials")

    def source(self, main, supplement):
        for label, src in (("main.tex", main), ("supplements.tex", supplement)):
            self.scan(src, label)
            fields = [
                (r"\\(?:icmlauthor|author|icmlcorrespondingauthor)\s*\{([^}]*)\}", ANONYMOUS),
                (
                    r"\\(?:icmlaffiliation\s*\{[^}]*\}|affiliation|address|icmladdress)\s*\{([^}]*)\}",
                    re.compile(
                        r"anonymous(?: (?:institution|affiliation|university|city|region|country))?(?: anonymous (?:city|region|country))*"
                    ),
                ),
                (r"\\icmlcorrespondingauthor\s*\{[^}]*\}\s*\{([^}]*)\}", PLACEHOLDER),
                (r"pdfauthor\s*=\s*\{?([^},\n]*)", ANONYMOUS),
            ]
            for pattern, allowed in fields:
                for m in re.finditer(pattern, src, flags=re.I):
                    field = m[1].strip()
                    if allowed not in (PLACEHOLDER, ANONYMOUS):
                        field = words(field)
                    if field and not allowed.fullmatch(field):
                        line = src.count("\n", 0, m.start()) + 1
                        self.flag(f"{label} line {line}", "author, affiliation or correspondence")
        main, supplement = [re.sub(r"(?m)(?<!\\)%.*", "", s) for s in (main, supplement)]
        source = main + "\n" + supplement
        for reason, pattern in {
            "article class": r"\\documentclass\s*\{article\}",
            "anonymous style": r"\\usepackage\s*(?:\[nohyperref\])?\s*\{icml2027\}",
            "ICML bibliography": r"\\bibliographystyle\s*\{icml2027\}",
            "anonymous notice": r"\\printAffiliationsAndNotice\s*\{\s*\}",
            "included supplement": r"\\(?:input|include)\s*\{(?:\./)?supplements(?:\.tex)?\}",
        }.items():
            if not re.search(pattern, main):
                self.flag("main.tex", f"missing {reason}")
        if re.search(
            r"\\(?:icmlshowauthorstrue|icmlfinalcopy|maketitle|geometry|newgeometry|PassOptionsToPackage\b[^}]*\b(?:accepted|preprint)\b)|\\usepackage\s*\[[^]]*(?:accepted|preprint)[^]]*\]\s*\{icml2027\}",
            source,
        ):
            self.flag("TeX", "review or layout override")
        markers = [
            r"\\section\*\s*\{Impact Statement\}",
            r"\\section\*\s*\{AI Disclosure(?: Statement)?\}",
            r"\\bibliography\s*\{",
            r"\\appendix\b",
        ]
        positions = [re.search(p, source, re.I) for p in markers]
        if not all(positions) or any(a.start() >= b.start() for a, b in pairwise(positions)):
            self.flag("TeX", "missing or misordered disclosures, references or appendix")

    def sections(self, pages):
        # Remove ICML review line numbers, then the repeated running title only.
        lines = [
            [
                s.strip()
                for s in page.splitlines()
                if s.strip() and not re.fullmatch(r"\s*\d{3}\s*", s)
            ]
            for page in pages
        ]
        headings = {}
        for page, block in enumerate(lines, 1):
            for i, line in enumerate(block):
                if re.fullmatch(
                    r"Impact Statement|AI Disclosure(?: Statement)?|References", line, re.I
                ):
                    headings.setdefault(line.casefold().removesuffix(" statement"), (page, i))
        keys = ("impact", "ai disclosure", "references")
        if any(k not in headings for k in keys) or not (
            headings[keys[0]] < headings[keys[1]] < headings[keys[2]]
        ):
            self.flag("PDF", "missing or misordered disclosure or reference headings")
            return
        page, i = headings["impact"]
        prefix = lines[page - 1][:i]
        if prefix and page >= 3 and lines[page - 2] and prefix[0] == lines[page - 2][0]:
            prefix = prefix[1:]
        last = page if prefix else page - 1
        print(
            f"Last main-text page={last} (limit 8). Excluded sections begin on pages "
            f"{page} (impact), {headings[keys[1]][0]} (AI), {headings[keys[2]][0]} (references), then appendices."
        )
        if last > 8:
            self.flag("PDF", "main text exceeds eight pages")

    def pdf(self, reader):
        metadata = reader.metadata or {}
        author = (metadata.get("/Author") or "").strip()
        if author and not ANONYMOUS.fullmatch(author):
            self.flag("metadata", "nonanonymous author")
        for key, value in metadata.items():
            self.scan(str(key) + " " + str(value), "metadata")
            if (
                key in ("/Creator", "/Producer")
                and value
                and not re.search(r"(?i)latex|pdftex|luatex|xdvipdfmx|xetex", str(value))
            ):
                self.flag("metadata", "unrecognised creator or producer")
        root = reader.root_object
        if "/Metadata" in root:
            self.scan(root["/Metadata"].get_data().decode("utf-8", "replace"), "XMP")
            if any(
                not ANONYMOUS.fullmatch(x.strip()) for x in (reader.xmp_metadata.dc_creator or [])
            ):
                self.flag("XMP", "nonanonymous creator")
        print(
            f"PDF pages={len(reader.pages)} metadata fields={len(metadata)} "
            f"anonymous or empty author={not author or bool(ANONYMOUS.fullmatch(author))} XMP={'/Metadata' in root}"
        )
        if "/Names" in root and any(k in root["/Names"] for k in ("/EmbeddedFiles", "/JavaScript")):
            self.flag("PDF", "embedded files or scripts")
        for name in reader.named_destinations:
            self.scan(name, "PDF destinations")
        # Also inspect non-rendered strings such as bookmarks, image provenance,
        # annotation bodies and chained links in compressed object streams.
        from pypdf.generic import DictionaryObject, IndirectObject

        ids = [(n, g) for g, group in reader.xref.items() if g < 65535 for n in group if n]
        ids.extend((n, 0) for n in reader.xref_objStm)
        for n, g in ids:
            obj = reader.get_object(IndirectObject(n, g, reader))
            if not isinstance(obj, DictionaryObject):
                continue
            if obj.get("/Type") in ("/Filespec", "/EmbeddedFile") or "/JS" in obj or "/AA" in obj:
                self.flag("PDF objects", "attachment or active content")
            for k in (
                "/Title",
                "/T",
                "/Contents",
                "/PTEX.FileName",
                "/Alt",
                "/ActualText",
                "/URI",
                "/Dest",
                "/F",
            ):
                if isinstance(obj.get(k), str):
                    # pdfTeX stores ./figures/example.pdf even for a clean anonymous build.
                    value = str(obj[k])
                    if (
                        k == "/PTEX.FileName"
                        and value.startswith("./figures/")
                        and ".." not in value
                    ):
                        value = value[2:]
                    self.scan(value, "PDF objects")
        pages = []
        for n, p in enumerate(reader.pages, 1):
            where = f"page {n}"
            if abs(float(p.mediabox.width) - 612) > 1 or abs(float(p.mediabox.height) - 792) > 1:
                self.flag(where, "not US letter")
            text = p.extract_text()
            if not text.strip():
                self.flag(where, "no extractable text")
            self.scan(text, where)
            pages.append(text)
            for ref in p.get("/Annots", []):
                annot = ref.get_object()
                if annot.get("/Subtype") != "/Link":
                    self.flag(where, "non-link annotation")
                if "/A" in annot:
                    action = annot["/A"]
                    if action.get("/S") not in ("/URI", "/GoTo"):
                        self.flag(where, "external file or active action")
                    if "/URI" in action and not re.match(r"(?i)^https?://", str(action["/URI"])):
                        self.flag(where, "non-web link")
                    for k in ("/URI", "/D"):
                        if k in action:
                            self.scan(action[k], where + " link")
        first = " ".join(pages[0].split())
        for reason, pattern in {
            "anonymous byline": r"Anonymous Authors\s*1?\s*Abstract",
            "anonymous address": r"Anonymous Institution, Anonymous City, Anonymous Region, Anonymous Country\.",
            "anonymous contact": r"Correspondence to:\s*Anonymous Author\s*<anon.email@domain.com>",
            "review notice": r"Under review by the International Conference on Machine Learning",
        }.items():
            if not re.search(pattern, first):
                self.flag("page 1", f"missing {reason}")
        self.sections(pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", nargs="?", type=Path, default=ROOT / "paper")
    parser.add_argument("--terms", type=Path)
    parser.add_argument("--require-raw", action="store_true")
    args = parser.parse_args()
    audit = Audit(private_terms(args.terms, args.require_raw))
    for filename, digest in OFFICIAL.items():
        if hashlib.sha256((args.paper / filename).read_bytes()).hexdigest() != digest:
            audit.flag(filename, "different from official ICML 2027 distribution")
    audit.source(
        *[
            (args.paper / name).read_text(encoding="utf-8")
            for name in ("main.tex", "supplements.tex")
        ]
    )
    pdf = args.paper / "main.pdf"
    size = pdf.stat().st_size
    print(f"PDF bytes={size} (limit 50000000)")
    if size > 50_000_000:
        audit.flag("PDF", "over 50 MB")
    audit.pdf(PdfReader(pdf))
    for (where, reason), n in sorted(audit.issues.items()):
        print(f"CHECK {where} | {reason} ({n})")
    print(
        f"Findings={sum(audit.issues.values())} URL strings={len(audit.urls)}. "
        "Manually review names, self-citations, URLs, figures and the page boundary."
    )
    return int(bool(audit.issues))


if __name__ == "__main__":
    logging.getLogger("pypdf").setLevel(logging.CRITICAL)
    try:
        sys.exit(main())
    except Exception as exc:
        # Filesystem and PDF parser exception messages may contain identifiers.
        print(
            f"Incomplete check ({type(exc).__name__}). Check inputs and dependencies.",
            file=sys.stderr,
        )
        sys.exit(2)
