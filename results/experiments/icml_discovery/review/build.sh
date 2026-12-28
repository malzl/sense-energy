#!/bin/bash
set -eu
cd "$(dirname "$0")"
where="$(mktemp -d)"
for pass in 1 2;do pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$where" evidence.tex > "$where/build.log" || { tail -15 "$where/build.log"; exit 1; };done
grep -E 'Overfull|Warning|^!|Output written' "$where/build.log" || true
cp "$where/evidence.pdf" ../evidence.pdf
