"""Build the task dataset folders (full_ds.csv, json/, PDF/) from the raw dataset."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from benchmark_analysis.io.consistency import FILE_TYPES, expected_rows


def task_table(df: pd.DataFrame, task: str, columns: list[str], id_col: str, event_col: str) -> pd.DataFrame:
    """Raw rows the task needs, in the original order, with only the task's columns."""
    rows = expected_rows(df, task, id_col, event_col)
    missing = set(columns) - set(df.columns)
    if missing:
        raise KeyError(f"Columns {sorted(missing)} not in the raw dataset")
    return df.iloc[rows["csv_line"] - 2][columns].reset_index(drop=True)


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
