import time

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, FloatObject, NameObject

from benchmark_analysis.io.pdf_images import IMAGE_COLUMNS, image_layer, image_layer_table, pdf_date_year


def make_pdf(path, mode="L", size=(300, 200), dpi=100, year="2008"):
    Image.new(mode, size).save(path, resolution=dpi, creationDate=time.strptime(year, "%Y"))
    return path


def nest_in_form(src, dst, scale=2.0):
    """Copy of src whose page draws its content inside a form XObject, scaled by `scale`."""
    writer = PdfWriter(clone_from=PdfReader(src))
    page = writer.pages[0]
    w, h = float(page.mediabox.width), float(page.mediabox.height)
    form = DecodedStreamObject()
    form.set_data(page.get_contents().get_data())
    form.update({
        NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Form"),
        NameObject("/BBox"): ArrayObject([FloatObject(0), FloatObject(0), FloatObject(w), FloatObject(h)]),
        NameObject("/Matrix"): ArrayObject([FloatObject(scale), FloatObject(0), FloatObject(0), FloatObject(scale),
                                            FloatObject(0), FloatObject(0)]),
        NameObject("/Resources"): page["/Resources"],
    })
    content = DecodedStreamObject()
    content.set_data(b"q /Fm0 Do Q")
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/Fm0"): writer._add_object(form)})})
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(dst)
    return dst


@pytest.mark.parametrize("mode, fmt, color, bpc, bpp", [
    ("L", "jpeg", "gray", 8, 8), ("RGB", "jpeg", "rgb", 8, 24), ("1", "ccitt", "bilevel", 1, 1)])
def test_image_layer(tmp_path, mode, fmt, color, bpc, bpp):
    out = image_layer(make_pdf(tmp_path / "p.pdf", mode))
    assert out["image_format"] == fmt and out["color_mode"] == color
    assert (out["width_px"], out["height_px"]) == (300, 200)
    assert out["dpi"] == pytest.approx(100)
    assert (out["bits_per_component"], out["bits_per_pixel"], out["n_images"]) == (bpc, bpp, 1)
    assert out["digitization_year"] == 2008


def test_image_in_scaled_form(tmp_path):
    out = image_layer(nest_in_form(make_pdf(tmp_path / "p.pdf", dpi=150), tmp_path / "nested.pdf", scale=2.0))
    assert out["width_px"] == 300 and out["n_images"] == 1
    assert out["dpi"] == pytest.approx(75)  # drawn twice as large -> half the resolution


def test_image_layer_table(tmp_path):
    make_pdf(tmp_path / "b.pdf", year="1985")  # implausible digitization year
    make_pdf(tmp_path / "a.pdf", "RGB")
    table = image_layer_table(pd.DataFrame({"file_name": ["b", "a"]}), tmp_path)
    assert table.columns.tolist() == ["file_name", *IMAGE_COLUMNS]
    assert table["file_name"].tolist() == ["b", "a"]
    assert table["color_mode"].tolist() == ["gray", "rgb"]
    assert np.isnan(table.loc[0, "digitization_year"]) and table.loc[1, "digitization_year"] == 2008
    with pytest.raises(FileNotFoundError):
        image_layer_table(pd.DataFrame({"file_name": ["missing"]}), tmp_path)


def test_pdf_date_year():
    assert pdf_date_year("D:20070301230204+01'00'") == 2007
    assert pdf_date_year("D:20091026013129") == 2009
    assert np.isnan(pdf_date_year("D:00000101000000")) and np.isnan(pdf_date_year(None))
