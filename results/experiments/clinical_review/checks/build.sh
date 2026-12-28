#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
for pass in 1 2; do
    pdflatex -interaction=nonstopmode -halt-on-error -file-line-error analysis.tex > checks/build.log || { tail -25 checks/build.log; exit 1; }
done
grep -E 'Warning|Overfull|Output written' analysis.log || true
