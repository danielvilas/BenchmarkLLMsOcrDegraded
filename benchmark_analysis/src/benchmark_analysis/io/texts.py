"""OCR texts of the source pages (raw/dataset/json/<file_name>.json, schema.org NewsArticle)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

TEXT_FIELD = "articleBody"


def page_ids(json_dir: Path, id_col: str = "file_name") -> pd.DataFrame:
    """One row per JSON file in json_dir, with its name without extension (sorted), in column id_col.

    The ID refers to both json/<id>.json and PDF/<id>.pdf.
    """
    names = sorted(p.stem for p in Path(json_dir).glob("*.json"))
    return pd.DataFrame({id_col: names})


def add_text(df: pd.DataFrame, json_dir: Path, id_col: str = "file_name", text_col: str = "text") -> pd.DataFrame:
    """Copy of df with text_col: the articleBody of json_dir/<id>.json ("" if the field is missing or null)."""
    def read(page_id: str) -> str:
        try:
            data = json.loads((Path(json_dir) / f"{page_id}.json").read_text(encoding="utf-8"))
            return data.get(TEXT_FIELD) or ""
        except Exception as e:
            print(f"Error occurred while reading {page_id}: {e}")
            raise e

    return df.assign(**{text_col: df[id_col].map(read)})
