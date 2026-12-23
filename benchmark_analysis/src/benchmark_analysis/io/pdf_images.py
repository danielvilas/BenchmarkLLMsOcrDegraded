"""Image layer (the scan) of the page PDFs in raw/dataset/PDF.

Every page PDF has one page whose scan is an image XObject, drawn on the page directly or inside a form
XObject. The scan is the largest image drawn on the page (by pixel count); a few pages have more images.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from pypdf.generic import ContentStream

# Last filter of the image stream (the codec of the pixels) -> format name
_FORMATS = {
    "/DCTDecode": "jpeg",
    "/JPXDecode": "jpeg2000",
    "/CCITTFaxDecode": "ccitt",
    "/JBIG2Decode": "jbig2",
    "/FlateDecode": "flate",
    "/LZWDecode": "lzw",
    "/RunLengthDecode": "runlength",
}
_COMPONENTS = {"/DeviceGray": 1, "/CalGray": 1, "/DeviceRGB": 3, "/CalRGB": 3, "/Lab": 3, "/DeviceCMYK": 4}
_COLOR_NAMES = {1: "gray", 3: "rgb", 4: "cmyk"}
# Reasonable range for a digitization date; anything else (e.g. year 0000) is treated as missing
_YEAR_RANGE = (1990, 2100)

IMAGE_COLUMNS = [
    "image_format", "width_px", "height_px", "dpi", "color_mode", "bits_per_component", "bits_per_pixel",
    "n_images", "pdf_producer", "digitization_year",
]


def image_layer_table(df: pd.DataFrame, pdf_dir: Path, id_col: str = "file_name") -> pd.DataFrame:
    """id_col and IMAGE_COLUMNS for each page of df, read from pdf_dir/<id>.pdf (FileNotFoundError if missing).

    - image_format: codec of the scan (jpeg, jpeg2000, ccitt, jbig2, flate, ...).
    - width_px, height_px: size of the scan in pixels.
    - dpi: effective resolution, pixels per inch of the size the scan is drawn at on the page
      (mean of the horizontal and vertical values). Not the dpi in the JPEG header, which is often a default.
    - color_mode: bilevel (1 bit gray), gray, rgb, cmyk, indexed or other; bits_per_component as stored;
      bits_per_pixel = bits_per_component x colour components (colour depth).
    - n_images: images drawn on the page.
    - pdf_producer: software that wrote the PDF (Info /Producer).
    - digitization_year: year of the PDF creation date (Info /CreationDate), written by the scanning/OCR
      software; NaN if missing or invalid (pages re-saved by pypdf lost it).
    """
    rows = [image_layer(Path(pdf_dir) / f"{page_id}.pdf") for page_id in df[id_col]]
    return pd.concat([df[[id_col]].reset_index(drop=True), pd.DataFrame(rows, columns=IMAGE_COLUMNS)], axis=1)


def image_layer(pdf_path: Path) -> dict:
    try:
        return _image_layer(pdf_path)
    except Exception as e:
        print(f"Error occurred while reading {pdf_path}: {e}")
        raise e

def _image_layer(pdf_path: Path) -> dict:
    """IMAGE_COLUMNS for the first page of one PDF (see image_layer_table)."""
    if not Path(pdf_path).is_file():
        raise FileNotFoundError(pdf_path)
    reader = PdfReader(pdf_path)
    page = reader.pages[0]
    draws = _image_draws(page.get_contents(), page.get("/Resources"), reader, _IDENTITY)
    info = reader.metadata or {}
    out = dict.fromkeys(IMAGE_COLUMNS, np.nan)
    out.update(n_images=len(draws), pdf_producer=info.get("/Producer"),
               digitization_year=pdf_date_year(info.get("/CreationDate")))
    if not draws:
        return out
    image, ctm = max(draws, key=lambda d: d[0]["/Width"] * d[0]["/Height"])
    width, height = int(image["/Width"]), int(image["/Height"])
    # Drawn size in points: the image unit square mapped through the current transformation matrix
    drawn_w, drawn_h = np.hypot(ctm[0], ctm[1]), np.hypot(ctm[2], ctm[3])
    mode, components = _color(image)
    bpc = int(image.get("/BitsPerComponent", 1))
    out.update(
        image_format=_format(image), width_px=width, height_px=height,
        dpi=(width * 72 / drawn_w + height * 72 / drawn_h) / 2 if drawn_w and drawn_h else np.nan,
        color_mode="bilevel" if mode == "gray" and bpc == 1 else mode,
        bits_per_component=bpc, bits_per_pixel=bpc * components if components else np.nan,
    )
    return out


def pdf_date_year(value) -> float:
    """Year of a PDF date string (D:YYYY...), NaN if missing or outside the plausible range."""
    m = re.match(r"(?:D:)?(\d{4})", str(value)) if value else None
    year = int(m.group(1)) if m else None
    return float(year) if year and _YEAR_RANGE[0] <= year <= _YEAR_RANGE[1] else np.nan


_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _multiply(m, n):
    """PDF matrix product m x n (m applied first)."""
    a, b, c, d, e, f = m
    return (a * n[0] + b * n[2], a * n[1] + b * n[3], c * n[0] + d * n[2], c * n[1] + d * n[3],
            e * n[0] + f * n[2] + n[4], e * n[1] + f * n[3] + n[5])


def _image_draws(contents, resources, reader, ctm) -> list[tuple]:
    """(image dict, CTM) for every image drawn by a content stream, following form XObjects."""
    if contents is None:
        return []
    xobjects = resources.get_object().get("/XObject", {}) if resources is not None else {}
    xobjects = xobjects.get_object() if hasattr(xobjects, "get_object") else xobjects
    draws, stack, current = [], [], ctm
    for operands, op in ContentStream(contents, reader).operations:
        if op == b"q":
            stack.append(current)
        elif op == b"Q":
            current = stack.pop() if stack else ctm
        elif op == b"cm":
            current = _multiply(tuple(float(x) for x in operands), current)
        elif op == b"Do" and operands[0] in xobjects:
            obj = xobjects[operands[0]].get_object()
            if obj.get("/Subtype") == "/Image":
                draws.append((obj, current))
            elif obj.get("/Subtype") == "/Form":
                matrix = tuple(float(x) for x in obj.get("/Matrix", _IDENTITY))
                draws += _image_draws(obj, obj.get("/Resources"), reader, _multiply(matrix, current))
    return draws


def _format(image) -> str:
    filters = image.get("/Filter")
    if filters is None:
        return "raw"
    filters = filters.get_object()
    last = str(filters[-1] if isinstance(filters, list) else filters)
    return _FORMATS.get(last, last.lstrip("/").lower())


def _color(image) -> tuple[str, int | None]:
    """(colour mode, number of components) of an image dict."""
    if image.get("/ImageMask"):
        return "bilevel", 1
    space = image.get("/ColorSpace")
    space = space.get_object() if space is not None else None
    if space is None:  # JPEG 2000 may carry its colour space in the codestream
        return "other", None
    name = str(space[0] if isinstance(space, list) else space)
    if name in _COMPONENTS:
        n = _COMPONENTS[name]
        return _COLOR_NAMES[n], n
    if name == "/ICCBased":
        n = int(space[1].get_object().get("/N", 0))
        return _COLOR_NAMES.get(n, "other"), n or None
    if name == "/Indexed":
        return "indexed", 1
    return "other", None
