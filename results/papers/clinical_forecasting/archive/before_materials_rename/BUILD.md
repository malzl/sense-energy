# Manuscript source

From the extracted directory, run python3 build.py with a TeX Live installation that includes pdfLaTeX and BibTeX. The script builds all three documents in a temporary directory, checks for unresolved references and overfull boxes, then copies the PDFs to the source directory.

- main.pdf contains the complete manuscript and supplementary information.
- journal_order.pdf contains the article with Introduction and the availability statements before References.
- supplementary_information.pdf contains the supporting methods, results and references.

For a manual build, compile main.tex with pdfLaTeX, run BibTeX on main and run pdfLaTeX three more times. Keep main.aux in the build directory to resolve references between the separate files. Use the same sequence for journal_order.tex. Compile supplementary_information.tex with pdfLaTeX three times without BibTeX.

The figure panels are supplied as PDFs. This archive reproduces the manuscript from the source text and figures. It excludes the restricted research data and the analysis code.
