#!/usr/bin/env bash
# Embed the standard PDF fonts in each vector figure.
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
dest="${1:?Pass a new destination directory for the embedded figures}"
mkdir -p "$dest"
if [ "$(cd "$dest" && pwd)" = "$base/plots" ]; then
    echo "Use a separate directory for the output." >&2
    exit 1
fi
for name in windows coverage comparisons compatibility runtime hospital
do
    gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 \
        -dEmbedAllFonts=true -dSubsetFonts=true -dAutoRotatePages=/None \
        -sOutputFile="$dest/$name.pdf" -c '<</NeverEmbed []>> setdistillerparams' \
        -f "$base/plots/$name.pdf"
done

