"""Step 2: check that raw/ciena_results has one run folder per model x summary strategy for every task.

Expected layout: raw/ciena_results/<task folder>/<model>-<summary strategy>/ (config: task_folders,
models, summary_strategies). Reports missing and unexpected folders, and the number of runs per task.
Writes data/checks/ciena_run_folders.csv; exits with code 1 if any folder is missing or unexpected.
"""
import sys

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.ciena import RUN_OK, check_run_folders


def main() -> int:
    cfg = load_config()
    models, summary_strategies = list(cfg["models"]), list(cfg["summary_strategies"])
    print(f"Expected per task: {len(models)} models x {len(summary_strategies)} summary strategies "
          f"= {len(models) * len(summary_strategies)} run folders")

    result = check_run_folders(
        project_path(cfg["paths"]["ciena_results"]), cfg["task_folders"], models, summary_strategies)

    runs = result[result["status"] == RUN_OK]
    print("\nRun folders found (rows: model, columns: summary strategy):")
    for task in cfg["task_folders"]:
        grid = (runs[runs["task"] == task].assign(found="x")
                .pivot(index="model", columns="summary_strategy", values="found")
                .reindex(index=models, columns=summary_strategies).fillna("MISSING"))
        print(f"\n=== {task} ({(runs['task'] == task).sum()} runs) ===\n{grid.to_string()}")

    counts = runs.groupby("task").size().reindex(list(cfg["task_folders"]), fill_value=0)
    same = counts.nunique() == 1
    print(f"\nRuns per task: {counts.to_dict()} -> {'same number' if same else 'DIFFERENT numbers'}")

    problems = result[result["status"] != RUN_OK]
    if len(problems):
        print(f"\nProblems:\n{problems.to_string(index=False)}")

    out = project_path(cfg["paths"]["checks"]) / "ciena_run_folders.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    ok = problems.empty and same
    print(f"\n{'OK: all run folders present' if ok else f'FAILED: {len(problems)} problems'} -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
