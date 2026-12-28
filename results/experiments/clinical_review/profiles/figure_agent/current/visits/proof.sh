#!/bin/bash
# Page proof of the four-panel Figure 7 on a copy of the live article. The live files are only read.
set -e
V=$(cd "$(dirname "$0")" && pwd); LIVE=$V/../../../revision; PY=$V/../../../../../../../.venv/bin/python
R=$(mktemp -d); trap 'rm -rf "$R"' EXIT
cp -r "$LIVE"/. "$R"/; python3 "$V/apply_visits.py" "$R"
cd "$R"; python3 build.py > build.log 2>&1 || { tail -n 3 build.log; echo "BUILD FAILED, proofs not replaced"; exit 1; }
p=$($PY -c "
from pypdf import PdfReader
P=[p.extract_text().replace('\n',' ') for p in PdfReader('main.pdf').pages]
assert not any('??' in t for t in P); n=[i+1 for i,t in enumerate(P) if 'rarely at the same sites' in t]; assert len(n)==1; print(n[0])")
mkdir -p "$V/proof"; cp main.pdf "$V/proof/main_proof.pdf"; cp supplements.pdf "$V/proof/supplements_proof.pdf"
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dFirstPage=$p -dLastPage=$p -sOutputFile="$V/proof/figure7_page.pdf" main.pdf > /dev/null 2>&1
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -sColorConversionStrategy=Gray -dProcessColorModel=/DeviceGray -dFirstPage=$p -dLastPage=$p -sOutputFile="$V/proof/figure7_page_grey.pdf" main.pdf > /dev/null 2>&1
echo "proof built, figure on page $p"
