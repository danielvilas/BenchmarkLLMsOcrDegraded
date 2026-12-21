import json

import numpy as np
import pandas as pd
import pytest

from benchmark_analysis.io.texts import add_text, page_ids
from benchmark_analysis.ocr_quality import quality_report, uwr_by, uwr_table


def test_page_ids_and_add_text(tmp_path):
    (tmp_path / "b.json").write_text(json.dumps({"articleBody": "hola mundo"}), encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps({"articleBody": None}), encoding="utf-8")
    (tmp_path / "c.pdf").write_text("not a json")
    ids = page_ids(tmp_path)
    assert ids.columns.tolist() == ["file_name"]
    assert ids["file_name"].tolist() == ["a", "b"]
    assert add_text(ids, tmp_path)["text"].tolist() == ["", "hola mundo"]


class FakeScorer:
    """Stands in for unknown_words_ratio.UWR: UWR = share of words written in upper case."""

    def calc_UWR_df(self, in_ds, text_col="text", nlp_col="NLP", uwr_col="UWR", exlude_stop=True):
        words = in_ds[text_col].str.split()
        in_ds[nlp_col] = words
        in_ds[uwr_col] = words.map(lambda w: sum(x.isupper() for x in w) / len(w) if w else 0.0)
        return in_ds


def test_uwr_table():
    df = pd.DataFrame({"file_name": ["a", "b"], "text": ["XX yy", "  "], "other": [1, 2]})
    out = uwr_table(df, FakeScorer())
    assert out.columns.tolist() == ["file_name", "uwr", "empty_text"]
    assert out.values.tolist() == [["a", 0.5, False], ["b", 0.0, True]]
    assert df.columns.tolist() == ["file_name", "text", "other"]  # input not modified


PAGES = pd.DataFrame({
    "file_name": ["hoy_1975_01_02_page_0001", "hoy_1981_01_02_page_0001", "extremadura_1923_09_18_page_0001"],
    "uwr": [0.1, 0.3, 0.0], "empty_text": [False, False, True],
    "image_format": ["jpeg", "jpeg", "ccitt"], "width_px": [1500, 1500, 3000], "height_px": [2000, 2000, 4000],
    "dpi": [150.02, 149.98, 300.1], "color_mode": ["rgb", "rgb", "bilevel"], "bits_per_component": [8, 8, 1],
    "bits_per_pixel": [24, 24, 1], "n_images": [1, 1, 1], "pdf_producer": ["x", "x", None],
    "digitization_year": [2007.0, 2007.0, float("nan")],
})


def test_uwr_by_ignores_empty_texts():
    out = uwr_by(PAGES, "digitization_year")
    assert out.index.tolist() == [2007.0, "unknown"]
    assert out["pages"].tolist() == [2, 1]
    assert out.loc[2007.0, "uwr_mean"] == pytest.approx(0.2)
    assert np.isnan(out.loc["unknown", "uwr_mean"])  # only an empty text


def test_quality_report():
    report = quality_report(PAGES, spacy_model="es_core_news_md")
    assert report.startswith("# Page quality report")
    assert "with empty OCR text: 1" in report and "`es_core_news_md`" in report
    assert "## Papers compared" in report and "| Extremadura | 1 |" in report and "| Hoy | 2 | 0.2 |" in report
    # one section per paper, in that order, each with its own group tables
    assert report.index("## Extremadura") < report.index("## Hoy")
    hoy = report[report.index("## Hoy"):]
    for heading in ("### Unknown Words Ratio", "### UWR by publication decade", "### UWR by image format",
                    "### UWR by digitization year", "### UWR by PDF producer"):
        assert heading in hoy and report.count(heading) == 2
    assert "| 1970s | 1 | 0.1 |" in hoy and "| 150 | 2 | 0.2 |" in hoy
    assert "1970s" not in report[:report.index("## Hoy")]  # Extremadura page is from the 1920s
