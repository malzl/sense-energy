# Nature Communications manuscript

Select **main.tex** in Overleaf for the article or **supplements.tex** for the supplementary materials. Each compiles independently with pdfLaTeX. The article also uses BibTeX. See [the project guide](README.md) for cross references.

For a local build run `python3 build.py` with TeX Live installed. The script checks figure panels and references and writes **main.pdf** and **supplements.pdf**. **supplementary_data_1.csv** contains the aggregate SHAP contributions and sampling standard errors for Supplementary Table 6.
