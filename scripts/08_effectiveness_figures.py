"""Step 8: figures of the effectiveness section of the paper, from the predictions of step 5 and scores of step 6.

They show every CIENA_LLM run (config order and display labels); invalid outputs count as errors, as in step 6.
- detection_confusion: one confusion matrix per run (models in rows, summary strategies in columns), each with a
  letter to cite it in the text;
- classification_label_f1: F1 score of each classification label (impact type), one bar chart per label (2 x 2)
  with one bar per run, named <model>-<summary strategy>;
- classification_label_f1_ci: the same figure with the bootstrap confidence intervals as error bars.
Writes to out/figures/effectiveness/, for each figure, <name>.eps and .pdf (vector), .png (600 dpi, for Word) and
<name>_caption.txt; and data/metrics/detection_confusion.csv: the matrix counts, with the letter of each run.
"""
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.ciena import run_folder_name
from benchmark_analysis.metrics.scores import detection_confusion
from benchmark_analysis.viz.confusion import add_panel_letters, confusion_caption, confusion_figure
from benchmark_analysis.viz.label_scores import label_f1_caption, label_f1_figure
from benchmark_analysis.viz.style import save_figure


def save(fig: Figure, caption: str, folder: Path, name: str) -> None:
    """Save the figure in every format, with its caption."""
    paths = save_figure(fig, folder, name)
    (folder / f"{name}_caption.txt").write_text(caption + "\n", encoding="utf-8")
    print(f"{caption}\n-> {folder / name}{', '.join(p.suffix for p in paths)}, _caption.txt\n")


def main() -> None:
    cfg = load_config()
    models, strategies = cfg["models"], cfg["summary_strategies"]
    scores_dir = project_path(cfg["paths"]["scores"])
    out_dir = project_path(cfg["paths"]["effectiveness_figures"])
    scores_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Detection: confusion matrices
    table = pd.read_parquet(project_path(cfg["paths"]["predictions"]) / "detection.parquet")
    runs = [(m, s, run_folder_name(m, s)) for m in models for s in strategies]
    panels = add_panel_letters(detection_confusion(table, runs), models, strategies)
    panels.to_csv(scores_dir / "detection_confusion.csv", index=False)
    print(f"{panels.drop(columns='run').to_string(index=False)}\n-> {scores_dir / 'detection_confusion.csv'}\n")
    save(confusion_figure(panels, models, strategies, classes=("Drought", "No\ndrought")),
         confusion_caption(panels, models, strategies, "drought detection", "drought pages", "pages without drought"),
         out_dir, "detection_confusion")

    # Classification: F1 per label
    labels = [cfg["label_info"][col]["name"] for col in cfg["labels"]]
    per_label = pd.read_csv(scores_dir / "classification_f1_per_label.csv")
    save(label_f1_figure(per_label, labels, models, strategies), label_f1_caption(per_label, labels),
         out_dir, "classification_label_f1")
    save(label_f1_figure(per_label, labels, models, strategies, intervals=True),
         label_f1_caption(per_label, labels, cfg["evaluation"]["confidence_level"]),
         out_dir, "classification_label_f1_ci")


if __name__ == "__main__":
    main()
