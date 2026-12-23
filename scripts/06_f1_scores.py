"""Step 6: F1 scores (with precision and recall) of every CIENA_LLM run, from the prediction tables of step 5.

Invalid outputs count as errors (scored as the wrong answer, see benchmark_analysis.metrics.scores).
- detection: F1 of the positive class (page reports the event);
- classification: micro and macro F1 over the labels, and F1 per label.
Uncertainty: paired cluster bootstrap (see benchmark_analysis.metrics.bootstrap; config `evaluation`). Issues are
resampled with replacement, the same resamples for every run. It gives a confidence interval for every score
(<score>_low, <score>_high) and compares every pair of runs, with Holm's correction within each score.
Writes to data/metrics/: detection_f1.csv, classification_f1.csv, classification_f1_per_label.csv; and
f1_differences.csv (pairs of runs; score: detection_f1, classification_micro_f1 or classification_macro_f1).
"""
import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.ciena import run_folder_name
from benchmark_analysis.metrics.bootstrap import (
    Resamples, add_intervals, bootstrap_classification, bootstrap_detection, draw_resamples, issue_ids,
    paired_differences)
from benchmark_analysis.metrics.scores import classification_scores, detection_scores


def with_labels(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add the display labels of model and summary strategy (config `label`) after them."""
    out = df.assign(model_label=df["model"].map(lambda m: cfg["models"][m]["label"]),
                    strategy_label=df["summary_strategy"].map(lambda s: cfg["summary_strategies"][s]["label"]))
    first = ["model", "summary_strategy", "model_label", "strategy_label"]
    return out[first + [c for c in out.columns if c not in first]]


def grid(df: pd.DataFrame, value: str, cfg: dict) -> str:
    """Models x summary strategies table of one score and its confidence interval, in config order."""
    cells = df.apply(lambda r: f"{r[value]:.3f} [{r[f'{value}_low']:.3f}, {r[f'{value}_high']:.3f}]", axis=1)
    return (df.assign(cell=cells).pivot(index="model", columns="summary_strategy", values="cell")
            .reindex(index=list(cfg["models"]), columns=list(cfg["summary_strategies"])).to_string())


def resample(table: pd.DataFrame, task: str, cfg: dict) -> Resamples:
    """Bootstrap resamples of the issues of a prediction table."""
    ev = cfg["evaluation"]
    out = draw_resamples(issue_ids(table[cfg["dataset"]["id_col"]]), ev["bootstrap_iterations"], ev["seed"])
    print(f"{task}: {len(table)} pages in {out.n_issues} issues, {ev['bootstrap_iterations']} resamples")
    return out


def main() -> None:
    cfg = load_config()
    pred_dir, out_dir = project_path(cfg["paths"]["predictions"]), project_path(cfg["paths"]["scores"])
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [(m, s, run_folder_name(m, s)) for m in cfg["models"] for s in cfg["summary_strategies"]]
    labels = [cfg["label_info"][col]["name"] for col in cfg["labels"]]

    level = cfg["evaluation"]["confidence_level"]

    table = pd.read_parquet(pred_dir / "detection.parquet")
    samples = bootstrap_detection(table, runs, resample(table, "Detection", cfg))
    detection = with_labels(add_intervals(detection_scores(table, runs), samples, level), cfg)
    detection.to_csv(out_dir / "detection_f1.csv", index=False)

    differences = {"detection_f1": paired_differences(detection.set_index("run")["f1"], samples["f1"], level)}

    table = pd.read_parquet(pred_dir / "classification_onehot.parquet")
    samples, label_samples = bootstrap_classification(table, runs, labels, resample(table, "Classification", cfg))
    overall, per_label = classification_scores(table, runs, labels)
    overall = with_labels(add_intervals(overall, samples, level), cfg)
    per_label = with_labels(add_intervals(per_label, label_samples, level, key=["run", "label"]), cfg)
    overall.to_csv(out_dir / "classification_f1.csv", index=False)
    per_label.to_csv(out_dir / "classification_f1_per_label.csv", index=False)

    for score in ("micro_f1", "macro_f1"):
        differences[f"classification_{score}"] = paired_differences(
            overall.set_index("run")[score], samples[score], level)
    differences = pd.concat(differences, names=["score"]).reset_index(level="score").reset_index(drop=True)
    differences.to_csv(out_dir / "f1_differences.csv", index=False)

    print(f"\nScores with their {level:.0%} confidence interval")
    print(f"\nDetection F1 (positive class), {detection['pages'].iloc[0]} pages:\n{grid(detection, 'f1', cfg)}")
    print(f"\nClassification micro F1, {overall['pages'].iloc[0]} pages:\n{grid(overall, 'micro_f1', cfg)}")
    print(f"\nClassification macro F1:\n{grid(overall, 'macro_f1', cfg)}")
    for label in labels:
        sub = per_label[per_label["label"] == label]
        print(f"\nF1 {label} (support {sub['support'].iloc[0]}):\n{grid(sub, 'f1', cfg)}")
    summary = differences.groupby("score", sort=False)["significant"].agg(pairs="size", significant="sum")
    print(f"\nPairs of runs with a significant difference (Holm, alpha = {1 - level:.2f}):\n{summary.to_string()}")
    print(f"\n-> {out_dir}: detection_f1.csv, classification_f1.csv, classification_f1_per_label.csv, "
          "f1_differences.csv")


if __name__ == "__main__":
    main()
