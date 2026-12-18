"""Build the task dataset folders (full_ds.csv, json/, PDF/) from the raw dataset."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd

from benchmark_analysis.io.consistency import FILE_TYPES, expected_rows

# <paper>_YYYY_MM_DD_page_NNNN[_EDITION]; DD is 00 for pages from a monthly PDF
_FILE_NAME_DATE = re.compile(r"^[a-z]+_(\d{4})_(\d{2})_(\d{2})_page_\d{4}(?:_[A-Z]+)?$")
PUBLICATION_DATE = "publication_date"


def add_publication_date(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Add publication_date (DD/MM/YYYY; day 00 for monthly PDFs), taken from the issue date in the file name.

    The raw news_date column is not used: it has transcription errors (see notebooks/raw_dates.ipynb).
    Raises ValueError if a file name does not match the expected pattern.
    """
    parts = df[id_col].str.extract(_FILE_NAME_DATE)
    bad = df.loc[parts[0].isna(), id_col]
    if len(bad):
        raise ValueError(f"{len(bad)} file names without a date, e.g. {bad.head(3).tolist()}")
    return df.assign(**{PUBLICATION_DATE: parts[2] + "/" + parts[1] + "/" + parts[0]})


def task_table(
    df: pd.DataFrame, task: str, columns: list[str], id_col: str, event_col: str, label_cols: list[str] = ()
) -> pd.DataFrame:
    """One row per page with the task's columns, pages in the order of their first raw row.

    A page can have several raw rows (one per location). They are merged into the first one:
    - label columns (those of `columns` in `label_cols`, values "0"/"1") take the union over the
      page's rows, because the model reads the whole page and should find every impact on it;
    - every other task column must have the same value in all the page's rows (ValueError otherwise).
    The derived column publication_date (see add_publication_date) can be used as a task column.
    """
    t = _task_rows(df, task, columns, id_col, event_col, label_cols)
    return t.loc[~t["dropped"], columns].reset_index(drop=True)


def dropped_rows(
    df: pd.DataFrame, task: str, columns: list[str], id_col: str, event_col: str, label_cols: list[str] = ()
) -> pd.DataFrame:
    """Raw rows that task_table merges into an earlier row of the same page, with all their raw columns.

    Prefixed with: task; raw_line (line in the raw CSV); kept_raw_line and kept_task_line (lines, in
    the raw and in the task CSV, of the page's row that is kept); reason: `identical` if the row had
    the same task values as the kept row, `labels_merged` if its labels differed and were added to it.
    """
    if PUBLICATION_DATE in columns and PUBLICATION_DATE not in df.columns:
        df = add_publication_date(df, id_col)
    t = _task_rows(df, task, columns, id_col, event_col, label_cols)
    out = t[t["dropped"]]
    prefix = out[["raw_line", "kept_raw_line", "kept_task_line", "reason"]].reset_index(drop=True)
    return pd.concat([prefix, df.iloc[out["raw_line"] - 2].reset_index(drop=True)], axis=1).assign(task=task)[
        ["task", "raw_line", "kept_raw_line", "kept_task_line", "reason", *df.columns]
    ]


def _task_rows(
    df: pd.DataFrame, task: str, columns: list[str], id_col: str, event_col: str, label_cols: list[str]
) -> pd.DataFrame:
    """Task rows (task columns, labels already merged per page) with raw_line, dropped, kept_raw_line,
    kept_task_line and reason (for dropped rows)."""
    if PUBLICATION_DATE in columns and PUBLICATION_DATE not in df.columns:
        df = add_publication_date(df, id_col)
    missing = set(columns) - set(df.columns)
    if missing:
        raise KeyError(f"Columns {sorted(missing)} not in the raw dataset")
    labels = [c for c in columns if c in label_cols]
    others = [c for c in columns if c not in labels and c != id_col]

    rows = expected_rows(df, task, id_col, event_col)
    t = df.iloc[rows["csv_line"] - 2][columns].reset_index(drop=True)
    conflicts = t.groupby(id_col)[others].nunique().gt(1).any(axis=1) if others else pd.Series(dtype=bool)
    if conflicts.any():
        pages = conflicts[conflicts].index.tolist()
        raise ValueError(f"{len(pages)} pages have different {others} between their rows, e.g. {pages[:3]}")
    valid = t[labels].isin(["0", "1"]).all(axis=1)
    if not valid.all():
        raise ValueError(f"{(~valid).sum()} rows have label values other than '0'/'1'")

    page = t.groupby(id_col, sort=False)
    t["raw_line"] = rows["csv_line"].to_numpy()
    t["dropped"] = t[id_col].duplicated().to_numpy()
    first = t.loc[~t["dropped"], [id_col]].assign(kept_task_line=lambda k: range(2, len(k) + 2))
    t["kept_raw_line"] = page["raw_line"].transform("first")
    t["kept_task_line"] = t[id_col].map(first.set_index(id_col)["kept_task_line"])
    same_as_first = (t[columns] == page[columns].transform("first")).all(axis=1)
    t["reason"] = same_as_first.map({True: "identical", False: "labels_merged"}).where(t["dropped"], "")
    if labels:
        t[labels] = page[labels].transform("max")  # "1" > "0": union of the page's labels
    return t


def build_task_dataset(table: pd.DataFrame, id_col: str, raw_dir: Path, task_dir: Path, csv_name: str) -> Path:
    """Write table as task_dir/csv_name and copy the JSON and PDF of each page from raw_dir.

    The folder is built in a temporary sibling and only then replaces task_dir, so a failure
    leaves any existing task_dir untouched. Raises FileNotFoundError if a raw file is missing.
    """
    ids = table[id_col].unique()
    sources = [raw_dir / folder / f"{i}{ext}" for folder, ext in FILE_TYPES.items() for i in ids]
    missing = [p for p in sources if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} raw files missing, e.g. {missing[:3]}")

    tmp = task_dir.with_name(f".{task_dir.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    for folder in FILE_TYPES:
        (tmp / folder).mkdir(parents=True)
    for src in sources:
        shutil.copy2(src, tmp / src.parent.name / src.name)
    table.to_csv(tmp / csv_name, index=False)

    if task_dir.exists():
        shutil.rmtree(task_dir)
    tmp.rename(task_dir)
    return task_dir
