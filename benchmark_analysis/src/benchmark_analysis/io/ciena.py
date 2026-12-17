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
