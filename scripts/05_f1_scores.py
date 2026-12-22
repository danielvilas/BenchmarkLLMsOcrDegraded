"""Step 5: F1 scores (with precision and recall) of every CIENA_LLM run, from the prediction tables of step 4.

Invalid outputs count as errors (scored as the wrong answer, see benchmark_analysis.metrics.scores).
- detection: F1 of the positive class (page reports the event);
- classification: micro and macro F1 over the labels, and F1 per label.
Writes to data/metrics/: detection_f1.csv, classification_f1.csv, classification_f1_per_label.csv.
"""
import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.ciena import run_folder_name
from benchmark_analysis.metrics.scores import classification_scores, detection_scores


def with_labels(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add the display labels of model and summary strategy (config `label`) after them."""
    out = df.assign(model_label=df["model"].map(lambda m: cfg["models"][m]["label"]),
                    strategy_label=df["summary_strategy"].map(lambda s: cfg["summary_strategies"][s]["label"]))
    first = ["model", "summary_strategy", "model_label", "strategy_label"]
    return out[first + [c for c in out.columns if c not in first]]


def grid(df: pd.DataFrame, value: str, cfg: dict) -> str:
    """Models x summary strategies table of one score, in config order."""
    return (df.pivot(index="model", columns="summary_strategy", values=value)
            .reindex(index=list(cfg["models"]), columns=list(cfg["summary_strategies"]))
            .to_string(float_format="{:.3f}".format))


def main() -> None:
    cfg = load_config()
    pred_dir, out_dir = project_path(cfg["paths"]["predictions"]), project_path(cfg["paths"]["scores"])
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [(m, s, run_folder_name(m, s)) for m in cfg["models"] for s in cfg["summary_strategies"]]
    labels = [cfg["label_info"][col]["name"] for col in cfg["labels"]]

    detection = with_labels(detection_scores(pd.read_parquet(pred_dir / "detection.parquet"), runs), cfg)
    detection.to_csv(out_dir / "detection_f1.csv", index=False)

    overall, per_label = classification_scores(pd.read_parquet(pred_dir / "classification_onehot.parquet"),
                                               runs, labels)
    overall, per_label = with_labels(overall, cfg), with_labels(per_label, cfg)
    overall.to_csv(out_dir / "classification_f1.csv", index=False)
    per_label.to_csv(out_dir / "classification_f1_per_label.csv", index=False)

    print(f"Detection F1 (positive class), {detection['pages'].iloc[0]} pages:\n{grid(detection, 'f1', cfg)}")
    print(f"\nClassification micro F1, {overall['pages'].iloc[0]} pages:\n{grid(overall, 'micro_f1', cfg)}")
    print(f"\nClassification macro F1:\n{grid(overall, 'macro_f1', cfg)}")
    for label in labels:
        sub = per_label[per_label["label"] == label]
        print(f"\nF1 {label} (support {sub['support'].iloc[0]}):\n{grid(sub, 'f1', cfg)}")
    print(f"\n-> {out_dir}: detection_f1.csv, classification_f1.csv, classification_f1_per_label.csv")


if __name__ == "__main__":
    main()
