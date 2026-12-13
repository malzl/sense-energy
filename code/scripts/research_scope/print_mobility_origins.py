"""Print the Exeter visitor-origin section of the built research report as a standalone PDF."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from bs4 import BeautifulSoup

from sense_energy.config import PROJECT_ROOT, study_report_dir

HTML = PROJECT_ROOT / "results/site"
TITLE = "Do visitor origins help forecast hospital electricity demand?"
CSS = """
@page {
  size: A4; margin: 18mm 19mm 18mm;
  @bottom-left { content: "SENSE   /   Exeter visitor origins"; color: #586b73; font: 9pt sans-serif }
  @bottom-right { content: counter(page) " / " counter(pages); color: #586b73; font: 9pt sans-serif }
}
* { box-sizing: border-box }
body { margin: 0; color: #20353e; font: 10.2pt/1.34 'DejaVu Sans', sans-serif }
h1, h2 { color: #164e60; margin: 0 0 3.5mm; line-height: 1.13 }
h1 { font: bold 24pt/1.12 'DejaVu Serif', serif; max-width: 165mm }
h2 { font: bold 21pt/1.17 'DejaVu Serif', serif }
h2.new-page { break-before: page }
p { margin: 0 0 2.3mm; orphans: 2; widows: 2 }
.lead { font-size: 11.1pt; line-height: 1.36 }
figure { margin: 2.5mm 0 1mm; break-inside: avoid }
img { width: 96%; margin: auto; display: block }
figcaption { font-size: 8.4pt; line-height: 1.42; color: #43575f }
table { width: 100%; border-collapse: collapse; margin: 2.4mm 0 3mm;
        font-size: 9.1pt; line-height: 1.35; break-inside: avoid }
th { border-bottom: 1pt solid #29748a; background: #eff5f6 }
td { border-bottom: .45pt solid #cad5d7 }
th, td { text-align: left; padding: 1.1mm 1.8mm; vertical-align: top }
a { color: #155b72 }
code { font: 9.5pt monospace; color: #304c56 }
.credit { font: italic 8pt/1.4 'DejaVu Sans', sans-serif; color: #43575f }
"""


def main():
    source = BeautifulSoup((HTML / "forecast_error_anatomy.html").read_text(), "html.parser")
    start = source.find(id="visitor-origins-at-one-south-west-trust")
    if start is None:
        raise ValueError("Build the research documentation before exporting the section")
    nodes = []
    for node in start.find_next_siblings():
        if node.name in {"h2", "h3"}:
            break
        nodes.append(node)
    (figure,) = [node for node in nodes if node.name == "figure"]
    figure.img["src"] = (HTML / figure.img["src"]).as_uri()
    figure.img.attrs.pop("loading", None)
    for extra in figure.figcaption.select("a, code"):
        extra.decompose()
    nodes.remove(figure)
    (geography,) = [node for node in nodes if node.get_text().startswith("How much geography")]
    (implications,) = [
        node for node in nodes if node.get_text().startswith("Implications for the paper")
    ]
    nodes.remove(geography)
    nodes.remove(implications)
    blocks = []
    for i, node in enumerate(nodes):
        heading = node.strong.get_text() if node.name == "p" and node.strong else ""
        if heading.startswith("Can the geography"):
            blocks += [
                str(figure),
                str(implications),
                '<h2 class="new-page">Forecasting electricity import</h2>',
            ]
        if heading.startswith("Can other venues"):
            blocks += [
                '<h2 class="new-page">What the daily footfall counts explain</h2>',
                str(geography),
            ]
        if i == 0:
            node["class"] = "lead"
        if node.name == "p" and node.em and "The Oxford Partnership" in node.get_text():
            node["class"] = "credit"
        blocks.append(str(node))
    if sum('class="new-page"' in item for item in blocks) != 2:
        raise ValueError("Review section headings before paginating the report")
    body = "".join(blocks)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("This PDF export requires Chrome or Chromium")
    output = study_report_dir("mobility2") / "visitor_origins.pdf"
    with TemporaryDirectory() as temp:
        work = Path(temp)
        html = work / "report.html"
        html.write_text(
            f'<!DOCTYPE html><html lang="en-GB"><meta charset="utf-8"><title>{TITLE}</title>'
            f"<style>{CSS}</style><body><h1>{TITLE}</h1>{body}</body></html>"
        )
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-background-networking",
                "--no-pdf-header-footer",
                f"--user-data-dir={work / 'profile'}",
                f"--print-to-pdf={work / 'report.pdf'}",
                html.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=45,
        )
        shutil.copyfile(work / "report.pdf", output)


if __name__ == "__main__":
    main()
