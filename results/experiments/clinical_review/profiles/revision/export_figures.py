"""Export the article figures, retaining captions and original vector panels."""

import re
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent


def main():
    source = PdfReader(HERE / "main.pdf")
    figures = []
    for page in source.pages:
        matches = re.findall(r"^Fig\. (\d+) ([A-Z].+)", page.extract_text(), re.M)
        for tag, title in matches:
            number = int(tag)
            if number != len(figures) + 1:
                raise ValueError(f"Check caption and position of Figure {tag}")
            page.pop("/Annots", None)
            figures.append((page, f"Fig. {number} {title}"))
    assert len(figures) == 8
    for name, pages in [
        (f"figures_1-{len(figures)}", figures),
        *((f"figure{i + 1}", [page]) for i, page in enumerate(figures)),
    ]:
        doc = PdfWriter()
        doc.add_metadata(
            {
                "/Title": source.metadata.title
                + " — "
                + (pages[0][1] if len(pages) == 1 else f"Figures 1–{len(figures)}"),
                "/Author": source.metadata.author,
            }
        )
        for i, (page, label) in enumerate(pages):
            doc.add_page(page)
            doc.add_outline_item(label, i)
        if len(pages) > 1:
            doc.page_mode = "/UseOutlines"
        path = HERE / (name + ".pdf")
        doc.write(path)
        result = PdfReader(path, strict=True)
        assert len(result.pages) == len(result.outline) == len(pages)
        print(path.name, len(pages))


if __name__ == "__main__":
    main()
