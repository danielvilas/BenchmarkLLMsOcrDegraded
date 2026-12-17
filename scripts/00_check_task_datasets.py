"""Step 0: check that data/datasets/{detect,classify} can be rebuilt from raw/dataset.

For every row of full_ds.csv, the JSON and PDF must exist in both folders and be identical.
Exits with code 1 if any problem is found.
"""
import sys

import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.consistency import OK, check_task_files, expected_rows, unexpected_files
from benchmark_analysis.io.datasets import find_dataset_file, read_table


def main() -> int:
    cfg = load_config()
    cols = cfg["dataset"]
    raw_dir = project_path(cfg["paths"]["raw_dataset"])
    datasets_dir = project_path(cfg["paths"]["task_datasets"])
    src = find_dataset_file(raw_dir, cols["file"])
    df = read_table(src)
    print(f"Loaded {src.name}: {len(df)} rows, {df[cols['id_col']].nunique()} distinct pages")

    problems = []
    for task, folder in cfg["task_folders"].items():
        task_dir = datasets_dir / folder
        rows = expected_rows(df, task, cols["id_col"], cols["event_col"])
        result = check_task_files(rows, raw_dir, task_dir)
        extra = unexpected_files(rows, task_dir)

        print(f"\n=== {task} ({task_dir}) ===")
        print(f"Expected: {len(rows)} rows, {rows['text_id'].nunique()} distinct pages")
        print(result.groupby(["file_type", "status"]).size().rename("rows").to_string())
        print(f"Unexpected files: {len(extra)}")

        problems.append(result[result["status"] != OK].assign(task=task))
        problems.append(pd.DataFrame(
            [{"task": task, "text_id": p.stem, "file_type": p.parent.name, "status": "unexpected"} for p in extra]
        ))

    report = pd.concat(problems, ignore_index=True).reindex(
        columns=["task", "csv_line", "text_id", "file_type", "status"])
    report["csv_line"] = report["csv_line"].astype("Int64")
    out = project_path(cfg["paths"]["checks"]) / "task_dataset_problems.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)

    print(f"\n{'OK: no problems' if report.empty else f'FAILED: {len(report)} problems'} -> {out}")
    return 0 if report.empty else 1


if __name__ == "__main__":
    sys.exit(main())
