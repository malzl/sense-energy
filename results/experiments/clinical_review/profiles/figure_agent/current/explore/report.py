"""Builds report.html (exploratory findings for the user) from out/*.png and text.html."""

import base64
import io
import re
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent


def image(name, alt):
    folder = HERE / "out" if (HERE / f"out/{name}.png").exists() else HERE.parent / "visits/out"
    i = Image.open(folder / f"{name}.png").convert("RGB")
    w = min(i.width, 1800)
    b = io.BytesIO()
    i.resize((w, round(i.height * w / i.width)), Image.LANCZOS).quantize(128).save(b, "PNG", optimize=True)
    return f'<img src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}" alt="{alt}">'


text = (HERE / "text.html").read_text()
text = re.sub(r"\{\{(\w+)\|([^}]*)\}\}", lambda m: image(m[1], m[2]), text)
(HERE / "report.html").write_text(text)
print(round(len(text) / 1e6, 2), "MB")
