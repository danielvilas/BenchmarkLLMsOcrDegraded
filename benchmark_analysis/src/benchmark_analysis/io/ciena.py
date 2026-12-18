"""Read and inspect CIENA_LLM output (one folder per model x task, several JSON files)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def json_schema(obj: Any, depth: int = 0, max_depth: int = 3) -> str:
    """Compact description of a JSON object's shape (keys and types)."""
    pad = "  " * depth
    if depth >= max_depth:
        return f"{pad}{type(obj).__name__}"
    if isinstance(obj, dict):
        lines = []
        for k, v in list(obj.items())[:25]:
            if isinstance(v, (dict, list)):
                lines.append(f"{pad}{k}: {type(v).__name__}")
                lines.append(json_schema(v, depth + 1, max_depth))
            else:
                lines.append(f"{pad}{k}: {type(v).__name__} = {str(v)[:60]!r}")
        return "\n".join(lines)
    if isinstance(obj, list):
        head = f"{pad}[list of {len(obj)}]"
        return head + ("\n" + json_schema(obj[0], depth + 1, max_depth) if obj else "")
    return f"{pad}{type(obj).__name__}"


def inventory(base: Path) -> pd.DataFrame:
    """One row per JSON file: folder, file, size in KB."""
    rows = [
        {"folder": folder.name, "file": f.name, "kb": round(f.stat().st_size / 1024, 1)}
        for folder in sorted(p for p in base.iterdir() if p.is_dir())
        for f in sorted(folder.glob("*.json"))
    ]
    return pd.DataFrame(rows, columns=["folder", "file", "kb"])


def schema_examples(base: Path, inv: pd.DataFrame) -> dict[str, str]:
    """Schema of the first occurrence of each distinct JSON file name."""
    examples = {}
    for row in inv.drop_duplicates("file").itertuples():
        path = base / row.folder / row.file
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            examples[f"{row.file} (example: {row.folder})"] = json_schema(data)
        except json.JSONDecodeError as e:
            examples[f"{row.file} (example: {row.folder})"] = f"!!! invalid JSON: {e}"
    return examples


RUN_OK = "ok"
RUN_MISSING = "missing"
RUN_UNEXPECTED = "unexpected"


def run_folder_name(model: str, summary_strategy: str) -> str:
    """Folder of a CIENA_LLM run inside its task folder: <model>-<summary strategy>."""
    return f"{model}-{summary_strategy}"


def check_run_folders(
    base: Path, task_folders: dict[str, str], models: list[str], summary_strategies: list[str]
) -> pd.DataFrame:
    """Compare the run folders in base/<task folder>/ with the expected model x summary strategy grid.

    One row per task and folder: task, folder, model, summary_strategy (empty for unexpected folders),
    files (number of files directly in the folder, 0 if missing) and status:
    ok, missing (expected but absent) or unexpected (present but not in the grid).
    """
    expected = {run_folder_name(m, c): (m, c) for m in models for c in summary_strategies}
    rows = []
    for task, folder in task_folders.items():
        task_dir = base / folder
        present = {p.name: p for p in task_dir.iterdir() if p.is_dir()} if task_dir.is_dir() else {}
        for name in sorted(set(expected) | set(present)):
            model, summary_strategy = expected.get(name, ("", ""))
            path = present.get(name)
            rows.append({
                "task": task,
                "folder": f"{folder}/{name}",
                "model": model,
                "summary_strategy": summary_strategy,
                "files": sum(1 for p in path.iterdir() if p.is_file()) if path else 0,
                "status": RUN_OK if name in expected and path else RUN_MISSING if path is None else RUN_UNEXPECTED,
            })
    return pd.DataFrame(rows, columns=["task", "folder", "model", "summary_strategy", "files", "status"])
