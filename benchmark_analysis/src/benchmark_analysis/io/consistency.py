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
