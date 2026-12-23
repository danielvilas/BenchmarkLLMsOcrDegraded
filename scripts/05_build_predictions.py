"""Step 5: one prediction table per task, for the metric steps.

One row per page: file_name, uwr, empty_text (step 4), y_true (ground truth from the task datasets of step 1),
then one column per CIENA_LLM run, named <model>-<summary strategy>, with its prediction:
- detection: y_true and predictions 0/1;
- classification: y_true and predictions are lists of label names (English names of config label_info);
  also written one-hot: true_<label> and <model>-<summary strategy>.<label> columns, 0/1.
A cell is null where the run's output is invalid; such outputs count as errors in the metrics.
Writes data/predictions/{detection,classification,classification_onehot}.parquet, data/predictions/invalid_outputs.csv (one row per
invalid output, with the reason and the raw output) and data/predictions/invalid_rates.csv (per run).
"""
import sys

import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.ciena import read_run, run_folder_name
from benchmark_analysis.predictions import (
    check_subset, classification_truth, detection_truth, invalid_rates, onehot_table, prediction_table)


def main() -> int:
    cfg = load_config()
    id_col, event_col = cfg["dataset"]["id_col"], cfg["dataset"]["event_col"]
    datasets, ciena = project_path(cfg["paths"]["task_datasets"]), project_path(cfg["paths"]["ciena_results"])
    folders = cfg["task_folders"]
    labels = {col: cfg["label_info"][col] for col in cfg["labels"]}
    run_keys = [(m, s) for m in cfg["models"] for s in cfg["summary_strategies"]]

    quality = pd.read_csv(project_path(cfg["paths"]["ocr_quality"]) / "page_quality.csv")
    task_df = {task: pd.read_csv(datasets / folder / "full_ds.csv", dtype=str) for task, folder in folders.items()}
    check_subset(task_df["classification"][id_col], task_df["detection"][id_col])

    truth = {
        "detection": detection_truth(task_df["detection"], id_col, event_col),
        "classification": classification_truth(task_df["classification"], id_col,
                                               {c: info["name"] for c, info in labels.items()}),
    }
    outputs = {
        "detection": {cfg["ciena_detection_key"]: "y_pred"},
        "classification": {info["ciena_key"]: info["name"] for info in labels.values()},
    }

    out_dir = project_path(cfg["paths"]["predictions"])
    out_dir.mkdir(parents=True, exist_ok=True)
    invalid, rates = [], []
    for task, folder in folders.items():
        runs = [(m, s, read_run(ciena / folder / run_folder_name(m, s), id_col)) for m, s in run_keys]
        table, bad = prediction_table(truth[task], runs, outputs[task], quality, id_col,
                                      multilabel=task == "classification")
        path = out_dir / f"{task}.parquet"
        table.to_parquet(path, index=False)
        invalid.append(bad.assign(task=task))
        rates.append(invalid_rates(table, run_keys).assign(task=task))
        print(f"{task}: {len(table)} pages x {len(runs)} run columns, {len(bad)} invalid outputs -> {path}")
        if task == "classification":
            onehot = onehot_table(table, [run_folder_name(m, s) for m, s in run_keys],
                                  [info["name"] for info in labels.values()])
            onehot.to_parquet(out_dir / "classification_onehot.parquet", index=False)
            print(f"{task} one-hot: {onehot.shape[1]} columns -> {out_dir / 'classification_onehot.parquet'}")

    invalid = pd.concat(invalid, ignore_index=True)
    invalid = invalid[["task", *[c for c in invalid.columns if c != "task"]]]
    invalid.to_csv(out_dir / "invalid_outputs.csv", index=False)
    rates = pd.concat(rates, ignore_index=True)
    rates = rates[["task", *[c for c in rates.columns if c != "task"]]]
    rates.to_csv(out_dir / "invalid_rates.csv", index=False)

    shown = rates[rates["invalid"] > 0]
    print(f"\nRuns with invalid outputs ({len(shown)} of {len(rates)}):\n"
          f"{shown.to_string(index=False, float_format='{:.2%}'.format) if len(shown) else 'none'}")
    print(f"-> {out_dir / 'invalid_outputs.csv'}\n-> {out_dir / 'invalid_rates.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
