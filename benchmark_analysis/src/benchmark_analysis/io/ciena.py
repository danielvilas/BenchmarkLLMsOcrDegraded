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


# Files of a CIENA_LLM run folder
SUMMARY_FILE = "summary.csv"
PARSING_ERRORS_FILE = "parsing_errors.json"
EXCLUDED_FILE = "excluded_problematic_articles.csv"


def read_run(run_dir: Path, id_col: str = "file_name") -> pd.DataFrame:
    """CIENA_LLM output of one run, one row per page it reports on.

    Columns: id_col (stem of article_filename in summary.csv, or of the file name in the other files),
    raw_output (article_extracted_data as written, NaN for pages not in summary.csv),
    ciena_error (the exception CIENA_LLM recorded in parsing_errors.json, NaN if none) and
    excluded_reason (from excluded_problematic_articles.csv, NaN if the page was not excluded).
    Raises ValueError if summary.csv has a page twice.
    """
    run_dir = Path(run_dir)
    summary = pd.read_csv(run_dir / SUMMARY_FILE, dtype=str, keep_default_na=False)
    out = pd.DataFrame({id_col: summary["article_filename"].map(_stem),
                        "raw_output": summary["article_extracted_data"]})
    dup = out[id_col][out[id_col].duplicated()]
    if len(dup):
        raise ValueError(f"{run_dir}: {len(dup)} pages repeated in {SUMMARY_FILE}, e.g. {dup.head(3).tolist()}")

    errors = {}
    errors_path = run_dir / PARSING_ERRORS_FILE
    if errors_path.is_file():
        data = json.loads(errors_path.read_text(encoding="utf-8"))
        for section in ("extraction", "response_parsing"):
            for path, err in (data.get(section) or {}).get("parsing_errors", {}).items():
                message = err.get("exception", err) if isinstance(err, dict) else err
                errors[_stem(path)] = f"{section}: {message}"
    excluded = {}
    excluded_path = run_dir / EXCLUDED_FILE
    if excluded_path.is_file():
        ex = pd.read_csv(excluded_path, dtype=str, keep_default_na=False)
        excluded = {_stem(f): r for f, r in zip(ex["filename"], ex["reason"])}

    others = sorted((set(errors) | set(excluded)) - set(out[id_col]))
    out = pd.concat([out, pd.DataFrame({id_col: others, "raw_output": pd.NA})], ignore_index=True)
    return out.assign(ciena_error=out[id_col].map(errors), excluded_reason=out[id_col].map(excluded))


def _stem(path: str) -> str:
    """Page ID of a CIENA_LLM file path (./data/.../json/<id>.json -> <id>)."""
    return Path(str(path)).stem
