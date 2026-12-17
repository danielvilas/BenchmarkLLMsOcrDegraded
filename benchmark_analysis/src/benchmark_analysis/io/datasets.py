"""Load the full source dataset and derive the per-task datasets."""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

READERS = {
    ".csv": pd.read_csv,
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".parquet": pd.read_parquet,
    ".json": pd.read_json,
    ".jsonl": lambda p: pd.read_json(p, lines=True),
    ".xlsx": pd.read_excel,
}

_FLAG_MAP = {"1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0, "si": 1, "sí": 1}


@dataclass
class TaskDatasets:
    detection: pd.DataFrame       # text_id, text, has_event
    classification: pd.DataFrame  # text_id, text, labels (list[str])


def find_dataset_file(folder: Path, name: str | None = None) -> Path:
    if name:
        return folder / name
    files = [p for p in folder.iterdir() if p.suffix.lower() in READERS]
    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one dataset file in {folder}, found {[f.name for f in files]}. "
            "Set dataset.file in config/config.yaml."
        )
    return files[0]


def read_table(path: Path) -> pd.DataFrame:
    return READERS[path.suffix.lower()](path)


def parse_labels(value, sep: str = ";") -> list[str]:
    """Normalise labels stored as a list, a JSON/Python list string or a delimited string."""
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    s = str(value).strip()
    if s.startswith("["):
        for loader in (json.loads, ast.literal_eval):
            try:
                return [str(v).strip() for v in loader(s)]
            except (ValueError, SyntaxError):
                continue
    return [p.strip() for p in s.split(sep) if p.strip()]


def to_binary_flag(series: pd.Series) -> pd.Series:
    out = series.astype(str).str.strip().str.lower().map(_FLAG_MAP)
    if out.isna().any():
        bad = series[out.isna()].unique()[:10]
        raise ValueError(f"Unrecognised event flag values: {bad}")
    return out.astype(int)


def normalise_dataset(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """Rename source columns to the canonical schema and normalise flag/labels."""
    source = [cols["id_col"], cols["text_col"], cols["event_col"], cols["labels_col"]]
    missing = set(source) - set(df.columns)
    if missing:
        raise KeyError(f"Missing columns {missing}. Fix the dataset section of config/config.yaml.")
    out = df[source].rename(columns=dict(zip(source, ["text_id", "text", "has_event", "labels"])))
    out["has_event"] = to_binary_flag(out["has_event"])
    out["labels"] = out["labels"].apply(parse_labels, sep=cols.get("labels_sep", ";"))
    if not out["text_id"].is_unique:
        raise ValueError("Duplicate text IDs in the source dataset")
    return out


def build_task_datasets(df: pd.DataFrame) -> TaskDatasets:
    """Split a normalised dataset into the detection and classification datasets."""
    detection = df[["text_id", "text", "has_event"]].reset_index(drop=True)
    classification = df.loc[df["has_event"] == 1, ["text_id", "text", "labels"]].reset_index(drop=True)
    assert set(classification["text_id"]) <= set(detection["text_id"])
    return TaskDatasets(detection=detection, classification=classification)


def sanity_report(df: pd.DataFrame, tasks: TaskDatasets) -> list[str]:
    """Return human-readable warnings about the task datasets."""
    warnings = []
    balance = tasks.detection["has_event"].mean()
    if abs(balance - 0.5) > 0.01:
        warnings.append(f"Detection positive rate is {balance:.3f}, expected 0.500")
    n = (tasks.classification["labels"].str.len() == 0).sum()
    if n:
        warnings.append(f"{n} event texts have no labels")
    n = (df.loc[df["has_event"] == 0, "labels"].str.len() > 0).sum()
    if n:
        warnings.append(f"{n} non-event texts have labels")
    return warnings
