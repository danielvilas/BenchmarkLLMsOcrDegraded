import json

import pandas as pd

from benchmark_analysis.io.texts import add_text, page_ids
from benchmark_analysis.ocr_quality import uwr_table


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
