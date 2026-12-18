"""Check that the task dataset folders can be rebuilt from the raw dataset."""
from __future__ import annotations

import filecmp
from pathlib import Path

import pandas as pd

from benchmark_analysis.io.datasets import to_binary_flag

# Subfolder -> file extension, the same in the raw and the task folders
FILE_TYPES = {"json": ".json", "PDF": ".pdf"}

OK = "ok"
MISSING_IN_TASK = "missing_in_task"
MISSING_IN_RAW = "missing_in_raw"
MISSING_IN_BOTH = "missing_in_both"
DIFFERENT = "different"


def expected_rows(df: pd.DataFrame, task: str, id_col: str, event_col: str) -> pd.DataFrame:
    """Rows whose files a task must contain: all for detection, only events for classification."""
    rows = pd.DataFrame({"csv_line": range(2, len(df) + 2), "text_id": df[id_col].to_numpy()})
    if task == "detection":
        return rows
    if task == "classification":
        return rows[to_binary_flag(df[event_col]).to_numpy() == 1].reset_index(drop=True)
    raise ValueError(f"Unknown task: {task}")


def compare_files(raw_file: Path, task_file: Path) -> str:
    """Status of a raw/task file pair; contents are compared byte by byte."""
    in_raw, in_task = raw_file.is_file(), task_file.is_file()
    if not in_raw and not in_task:
        return MISSING_IN_BOTH
    if not in_raw:
        return MISSING_IN_RAW
    if not in_task:
        return MISSING_IN_TASK
    return OK if filecmp.cmp(raw_file, task_file, shallow=False) else DIFFERENT


def check_task_files(rows: pd.DataFrame, raw_dir: Path, task_dir: Path) -> pd.DataFrame:
    """One row per CSV row x file type: csv_line, text_id, file_type, status.

    Pages repeated in the CSV are compared once and reported on every row.
    """
    ids = rows["text_id"].unique()
    frames = []
    for folder, ext in FILE_TYPES.items():
        status = {i: compare_files(raw_dir / folder / f"{i}{ext}", task_dir / folder / f"{i}{ext}") for i in ids}
        frames.append(rows.assign(file_type=folder, status=rows["text_id"].map(status)))
    return pd.concat(frames, ignore_index=True)


def unexpected_files(rows: pd.DataFrame, task_dir: Path) -> list[Path]:
    """Files in the task's json/ and PDF/ folders that no expected row refers to."""
    ids = set(rows["text_id"])
    return [
        path
        for folder, ext in FILE_TYPES.items()
        if (task_dir / folder).is_dir()
        for path in sorted((task_dir / folder).iterdir())
        if not path.name.startswith(".") and (path.suffix != ext or path.stem not in ids)
    ]


def read_csv_text(path: Path) -> pd.DataFrame:
    """Read a CSV keeping every value as the exact text in the file (no type inference, no NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check_task_columns(task_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per missing or extra column: status, detail (the column name)."""
    missing = [c for c in columns if c not in task_df.columns]
    extra = [c for c in task_df.columns if c not in columns]
    return pd.DataFrame(
        [{"status": "missing_column", "detail": c} for c in missing]
        + [{"status": "extra_column", "detail": c} for c in extra],
        columns=["status", "detail"],
    )


def check_task_rows(expected: pd.DataFrame, task_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compare the task CSV with the raw rows it should contain, line by line.

    `expected` is the raw CSV filtered to the task's rows, in the original order.
    Values are compared for the `columns` present in both. Returns one row per line that
    does not match: csv_line (in the task CSV), text_id, status, detail.
    Statuses: missing_row, extra_row, wrong_file (other page than expected), different_values.
    """
    id_col = columns[0]
    shared = [c for c in columns if c in task_df.columns and c in expected.columns]
    rows = []
    for i in range(max(len(expected), len(task_df))):
        line = i + 2
        if i >= len(task_df):
            rows.append((line, expected[id_col].iat[i], "missing_row", ""))
        elif i >= len(expected):
            rows.append((line, task_df[id_col].iat[i] if id_col in task_df else "", "extra_row", ""))
        elif id_col in task_df and task_df[id_col].iat[i] != expected[id_col].iat[i]:
            rows.append((line, task_df[id_col].iat[i], "wrong_file", f"expected {expected[id_col].iat[i]}"))
        else:
            diff = [c for c in shared if task_df[c].iat[i] != expected[c].iat[i]]
            if diff:
                rows.append((line, expected[id_col].iat[i], "different_values", ";".join(diff)))
    return pd.DataFrame(rows, columns=["csv_line", "text_id", "status", "detail"])


def check_file_counts(task_dir: Path, instances: int) -> pd.DataFrame:
    """Compare the number of files in each of the task's json/ and PDF/ folders with its number of instances
    (rows of its full_ds.csv). Hidden files (e.g. .DS_Store) are not counted.

    One row per folder: file_type, files, instances, status (`ok` or `count_mismatch`).
    """
    rows = []
    for folder in FILE_TYPES:
        path = task_dir / folder
        files = sum(1 for p in path.iterdir() if p.is_file() and not p.name.startswith(".")) if path.is_dir() else 0
        rows.append({"file_type": folder, "files": files, "instances": instances,
                     "status": OK if files == instances else "count_mismatch"})
    return pd.DataFrame(rows, columns=["file_type", "files", "instances", "status"])
