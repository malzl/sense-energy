"""Stack three vector plates without resampling any data, text or map geometry."""

from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation

HERE = Path(__file__).resolve().parent
PARTS = ("estate_atlas.pdf", "weather_atlas.pdf", "activity_atlas.pdf")


def main():
    pages = [PdfReader(HERE / name).pages[0] for name in PARTS]
    width = float(pages[0].mediabox.width)
    if any(abs(float(p.mediabox.width) - width) > 0.3 for p in pages):
        raise ValueError("Atlas rows must have the same physical width")
    gap = 1.1 * 72 / 25.4
    height = sum(float(p.mediabox.height) for p in pages) + (len(pages) - 1) * gap
    writer = PdfWriter()
    canvas = writer.add_blank_page(width, height)
    y = height
    for page in pages:
        y -= float(page.mediabox.height)
        canvas.merge_transformed_page(page, Transformation().translate(0, y))
        y -= gap
    canvas.compress_content_streams()
    writer.add_metadata(
        {
            "/Title": "Observing electricity demand across English NHS sites",
            "/Subject": (
                "Meter data from SENSE. Building and estate records from NHS England and MHCLG. "
                "Contains OS data © Crown copyright and database right (OGL v3.0). "
                "Weather fields are modified ECMWF IFS Open Data, © ECMWF 2024, CC BY 4.0, "
                "doi:10.21957/open-data. Traffic data from National Highways, surveillance from UKHSA. "
                "This product contains data provided by The Oxford Partnership. Other than providing "
                "certain data sets, The Oxford Partnership has not been involved in the development "
                "of this product and accepts no responsibility whatsoever for the accuracy, completeness "
                "or reliability of this product, nor for any advice contained within it or for the use "
                "or reliance any reader may give to it."
            ),
        }
    )
    writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
    writer.write(HERE / "data_atlas.pdf")


if __name__ == "__main__":
    main()
