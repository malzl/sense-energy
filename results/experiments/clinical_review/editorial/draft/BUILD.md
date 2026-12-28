# Building the article and Supplementary Information

Run `python3 build.py` in this directory with TeX Live, pdfLaTeX and BibTeX installed. The script compiles both documents in a temporary directory, checks figure files, labels, bibliography and layout warnings, then writes **main.pdf** and **supplements.pdf**.

For a manual build run pdfLaTeX, BibTeX and pdfLaTeX twice on **main.tex**. Run pdfLaTeX at least twice on **supplements.tex**. The latter uses a numbered reference list in the source.

The two supplementary CSVs accompany the documents. Neither the underlying records nor the forecast arrays are needed for typesetting.
