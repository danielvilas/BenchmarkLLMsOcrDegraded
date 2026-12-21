"""OCR quality of the page texts: Unknown Words Ratio (UWR, library unknown_words_ratio)."""
from __future__ import annotations

import pandas as pd

UWR_COL = "uwr"
EMPTY_COL = "empty_text"
# unknown_words_ratio.UWR reads the spaCy docs from this column name (hardcoded in the library)
_NLP_COL = "NLP"


def uwr_table(df: pd.DataFrame, scorer, id_col: str = "file_name", text_col: str = "text") -> pd.DataFrame:
    """id_col, uwr and empty_text for each row of df (text in text_col); the text and spaCy columns are dropped.

    scorer: an unknown_words_ratio.UWR instance. Its calc_UWR_df tokenizes the texts itself
    (spacy_tokenize_df), so they are not tokenized beforehand. The library gives UWR 0.0 to a text with
    no words, so empty_text flags blank texts, whose 0.0 does not mean good OCR.
    """
    scored = scorer.calc_UWR_df(df[[id_col, text_col]].copy(), text_col=text_col, nlp_col=_NLP_COL, uwr_col=UWR_COL)
    return pd.DataFrame({
        id_col: scored[id_col].to_numpy(),
        UWR_COL: scored[UWR_COL].astype(float).to_numpy(),
        EMPTY_COL: scored[text_col].str.strip().eq("").to_numpy(),
    })
