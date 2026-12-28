#!/usr/bin/env bash
# Build the scratch draft for layout only. Arguments: pages to render (RES sets the resolution).
S=/tmp/claude-1018/s/717772030210/scratchpad/audit; P=/home/malzn/sense-energy/results/papers/icml_forecast_audit
mkdir -p $S/layout4/figures; cd $S/layout4; rm -f page_*.png
cp $S/draft4/paper/*.{tex,bib,sty,bst} .; cp $P/figures/*.pdf figures/; cp $S/draft4/paper/figures/*.pdf figures/ 2>/dev/null
tex() { pdflatex -interaction=nonstopmode -halt-on-error main.tex > tex.out 2>&1 || { grep -n "^!" -A4 tex.out | head -12; exit 1; }; }
tex; bibtex main > bib.out 2>&1; tex; tex
grep "Output written\|undefined" main.log | sort | uniq | tail -12; echo "overfull $(grep -c Overfull main.log)"
grep -o "newlabel{sec:[a-z]*}{{[^}]*}{[^}]*}" main.aux | tr '\n' ' '; echo; grep -o "newlabel{fig:[a-z]*}{{[^}]*}{[^}]*}" main.aux | head -7 | tr '\n' ' '; echo
grep -n "declstart" main.aux | head -2 | cut -c1-160
for p in "$@"; do gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r${RES:-80} -dFirstPage=$p -dLastPage=$p -sOutputFile=page_$p.png main.pdf & done; wait
