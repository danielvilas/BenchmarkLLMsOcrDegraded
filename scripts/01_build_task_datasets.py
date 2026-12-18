"""Step 1: build data/datasets/{detect,classify} from raw/dataset.

For each task: full_ds.csv with the task's rows (all for detection, has_sequia=True for
classification) and only its columns (config: task_columns), plus a copy of the JSON and PDF
of each page. Each page gets one row: the raw rows of a page (one per location) are merged, with the
union of their labels (config: labels); the rows merged into another are saved, with all their raw
columns, in data/checks/task_dataset_dropped_rows.csv. Existing task folders are replaced only with --overwrite.
Check the result with scripts/00_check_task_datasets.py.
"""
import argparse
import sys

import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.consistency import read_csv_text
from benchmark_analysis.io.datasets import find_dataset_file
from benchmark_analysis.io.task_datasets import build_task_dataset, dropped_rows, task_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true", help="replace existing task folders")
    args = parser.parse_args()

    cfg = load_config()
    cols = cfg["dataset"]
    raw_dir = project_path(cfg["paths"]["raw_dataset"])
    datasets_dir = project_path(cfg["paths"]["task_datasets"])
    src = find_dataset_file(raw_dir, cols["file"])
    df = read_csv_text(src)
    print(f"Loaded {src.name}: {len(df)} rows")

    existing = [datasets_dir / f for f in cfg["task_folders"].values() if (datasets_dir / f).exists()]
    if existing and not args.overwrite:
        print(f"Task folders already exist: {[str(p) for p in existing]}. Use --overwrite to replace them.")
        return 1

    tables = {
        task: task_table(df, task, cfg["task_columns"][task], cols["id_col"], cols["event_col"], cfg["labels"])
        for task in cfg["task_folders"]
    }
    assert set(tables["classification"][cols["id_col"]]) <= set(tables["detection"][cols["id_col"]])
    assert all(t[cols["id_col"]].is_unique for t in tables.values())

    dropped = pd.concat(
        [dropped_rows(df, task, cfg["task_columns"][task], cols["id_col"], cols["event_col"], cfg["labels"])
         for task in cfg["task_folders"]],
        ignore_index=True,
    )

    for task, folder in cfg["task_folders"].items():
        table = tables[task]
        out = build_task_dataset(table, cols["id_col"], raw_dir, datasets_dir / folder, src.name)
        reasons = dropped.loc[dropped["task"] == task, "reason"].value_counts().to_dict()
        print(f"{task}: {len(table)} rows, one per page (rows merged: {reasons}), "
              f"columns {list(table.columns)} -> {out}")

    dropped_csv = project_path(cfg["paths"]["checks"]) / "task_dataset_dropped_rows.csv"
    dropped_csv.parent.mkdir(parents=True, exist_ok=True)
    dropped.to_csv(dropped_csv, index=False)
    print(f"Dropped rows: {len(dropped)} -> {dropped_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
