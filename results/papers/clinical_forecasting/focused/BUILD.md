# Manuscript source

From the extracted directory, run python3 build.py with a TeX Live installation that includes pdfLaTeX and BibTeX. The script builds all three documents in a temporary directory, checks for unresolved references and overfull boxes, then copies the PDFs to the source directory.

- main.pdf contains the complete manuscript and supplementary materials.
- journal_order.pdf contains the article with Introduction and the availability statements before References.
- supplementary_materials.pdf contains Method details, Supplementary Results and Supplementary references.

For a manual build, compile main.tex with pdfLaTeX, run BibTeX on main and run pdfLaTeX three more times. Keep main.aux in the build directory to resolve references between the separate files. Use the same sequence for journal_order.tex. Compile supplementary_materials.tex with pdfLaTeX three times without BibTeX.

Supplementary Data 1 (supplementary_data_1.csv) contains aggregate SHAP contributions and sampling standard errors for Supplementary Table 6. The CSV accompanies the supplementary materials and requires no compilation.

The figure panels are supplied as PDFs. This archive reproduces the manuscript from the source text and figures. It excludes the restricted research data and the analysis code.
