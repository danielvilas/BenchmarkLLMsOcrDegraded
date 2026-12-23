"""Step 2: check that data/datasets/{detect,classify} can be rebuilt from raw/dataset.

For each task folder:
- full_ds.csv has exactly the task's columns (config: task_columns), and its rows are the
  raw rows the task needs (all for detection, has_sequia=True for classification),
  one per page, in the same order and with the same values (labels: union over the page's rows);
- for every one of those rows, the JSON and PDF exist in the task and raw folders and are identical;
- there are no other files in json/ and PDF/;
- at the end, the number of files in json/ and in PDF/ equals the number of rows of full_ds.csv.
Exits with code 1 if any problem is found.
"""
import sys

import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.consistency import (
    OK,
    check_file_counts,
    check_task_columns,
    check_task_files,
    check_task_rows,
    expected_rows,
    read_csv_text,
    unexpected_files,
)
from benchmark_analysis.io.datasets import find_dataset_file
from benchmark_analysis.io.task_datasets import task_table

REPORT_COLUMNS = ["task", "csv_line", "text_id", "file_type", "status", "detail"]


def main() -> int:
    cfg = load_config()
    cols = cfg["dataset"]
    raw_dir = project_path(cfg["paths"]["raw_dataset"])
    datasets_dir = project_path(cfg["paths"]["task_datasets"])
    src = find_dataset_file(raw_dir, cols["file"])
    df = read_csv_text(src)
    print(f"Loaded {src.name}: {len(df)} rows, {df[cols['id_col']].nunique()} distinct pages")

    problems = []
    instances = {}  # task -> rows of its full_ds.csv
    for task, folder in cfg["task_folders"].items():
        task_dir = datasets_dir / folder
        rows = expected_rows(df, task, cols["id_col"], cols["event_col"])
        print(f"\n=== {task} ({task_dir}) ===")
        print(f"Expected pages: {rows['text_id'].nunique()}")

        # full_ds.csv: columns and rows
        task_csv = task_dir / src.name
        if task_csv.is_file():
            task_df = read_csv_text(task_csv)
            instances[task] = len(task_df)
            columns = cfg["task_columns"][task]
            bad_cols = check_task_columns(task_df, columns)
            expected = task_table(df, task, columns, cols["id_col"], cols["event_col"], cfg["labels"])
            bad_rows = check_task_rows(expected, task_df, columns)
            print(f"{task_csv.name}: {len(task_df)} rows, columns {list(task_df.columns)}")
            print(f"  missing columns: {bad_cols.loc[bad_cols['status'] == 'missing_column', 'detail'].tolist()}")
            print(f"  extra columns:   {bad_cols.loc[bad_cols['status'] == 'extra_column', 'detail'].tolist()}")
            print(f"  rows not matching raw: {len(bad_rows)}"
                  + (f" ({bad_rows['status'].value_counts().to_dict()})" if len(bad_rows) else ""))
            problems += [bad_cols.assign(task=task, file_type="csv"),
                         bad_rows.assign(task=task, file_type="csv")]
        else:
            print(f"{task_csv.name}: MISSING")
            problems.append(pd.DataFrame([{"task": task, "file_type": "csv", "status": "missing_csv"}]))

        # json/ and PDF/ files
        result = check_task_files(rows, raw_dir, task_dir)
        extra = unexpected_files(rows, task_dir)
        print(result.groupby(["file_type", "status"]).size().rename("rows").to_string())
        print(f"Unexpected files: {len(extra)}")
        problems.append(result[result["status"] != OK].assign(task=task))
        problems.append(pd.DataFrame(
            [{"task": task, "text_id": p.stem, "file_type": p.parent.name, "status": "unexpected"} for p in extra]
        ))

    # Number of files vs. number of instances
    counts = pd.concat(
        [check_file_counts(datasets_dir / cfg["task_folders"][task], n).assign(task=task)
         for task, n in instances.items()],
        ignore_index=True,
    )[["task", "file_type", "files", "instances", "status"]]
    print(f"\n=== File counts ===\n{counts.to_string(index=False)}")
    bad = counts[counts["status"] != OK]
    problems.append(bad.assign(detail=bad["files"].astype(str) + " files, " + bad["instances"].astype(str) + " instances"))

    report = pd.concat(problems, ignore_index=True).reindex(columns=REPORT_COLUMNS)
    report["csv_line"] = report["csv_line"].astype("Int64")
    out = project_path(cfg["paths"]["checks"]) / "task_dataset_problems.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)

    print(f"\n{'OK: no problems' if report.empty else f'FAILED: {len(report)} problems'} -> {out}")
    return 0 if report.empty else 1


if __name__ == "__main__":
    sys.exit(main())
