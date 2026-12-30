"""Step 9: figures and tables of the summary strategies section of the paper, from the run differences of step 6.

One figure and one table per score with the change in F1 of each summary strategy with respect to the baseline strategy (config
`baseline_strategy`, no summary) of the same model: one bar per model and strategy (figure) or one row per
model (table), with the paired bootstrap confidence interval of the difference.
- detection_strategy_difference: F1 of the positive class;
- classification_strategy_difference: micro F1;
- classification_macro_strategy_difference: macro F1.
Writes to out/figures/summary_strategies/, for each figure, <name>.eps and .pdf (vector), .png (600 dpi, for Word)
and <name>_caption.txt; to out/tables/summary_strategies/, <name>.html (open in a browser, copy and paste into Word)
and <name>.csv: score of the baseline and difference of the other strategies; and data/metrics/strategy_differences.csv: the differences, with
their significance (step 6), which the figures and tables do not show.
"""
import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.ciena import run_folder_name
from benchmark_analysis.metrics.bootstrap import baseline_differences
from benchmark_analysis.tables import difference_grid, grid_html
from benchmark_analysis.viz.strategy_differences import strategy_difference_caption, strategy_difference_figure
from benchmark_analysis.viz.style import save_figure

# Figure and table name -> task as written in the caption, and scores of f1_differences.csv with the name to show
FIGURES = {
    "detection_strategy_difference": ("drought detection", {"detection_f1": "F1 score"}),
    "classification_strategy_difference": ("drought impact classification", {"classification_micro_f1": "micro F1 score"}),
    "classification_macro_strategy_difference": ("drought impact classification", {
        "classification_macro_f1": "macro F1 score"}),
}


def main() -> None:
    cfg = load_config()
    models, strategies, baseline = cfg["models"], cfg["summary_strategies"], cfg["baseline_strategy"]
    scores_dir = project_path(cfg["paths"]["scores"])
    out_dir = project_path(cfg["paths"]["strategy_figures"])
    tables_dir = project_path(cfg["paths"]["strategy_tables"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    level, base_label = cfg["evaluation"]["confidence_level"], strategies[baseline]["label"]

    runs = [(m, s, run_folder_name(m, s)) for m in models for s in strategies]
    pairs = pd.read_csv(scores_dir / "f1_differences.csv")
    differences = baseline_differences(pairs, runs, baseline)
    differences.to_csv(scores_dir / "strategy_differences.csv", index=False)
    print(f"{differences.round(4).to_string(index=False)}\n-> {scores_dir / 'strategy_differences.csv'}\n")

    for name, (task, scores) in FIGURES.items():
        fig = strategy_difference_figure(differences, scores, models, strategies, baseline)
        caption = strategy_difference_caption(scores, strategies, baseline, task, level)
        paths = save_figure(fig, out_dir, name)
        (out_dir / f"{name}_caption.txt").write_text(caption + "\n", encoding="utf-8")
        print(f"{caption}\n-> {out_dir / name}{', '.join(p.suffix for p in paths)}, _caption.txt\n")

        for score, score_name in scores.items():  # one score per figure
            grid = difference_grid(differences[differences["score"] == score], models, strategies, baseline)
            caption = (f"Effect of the summary strategies on the {score_name} of {task}. {base_label}: score of the "
                       f"model. Other columns: difference from {base_label} for the same model (positive: the summary "
                       f"improves the score), with its {level:.0%} paired bootstrap confidence interval in brackets. "
                       "Invalid model outputs count as errors.")
            grid.to_csv(tables_dir / f"{name}.csv")
            (tables_dir / f"{name}.html").write_text(grid_html(grid, caption, bold=None), encoding="utf-8")
            print(f"{caption}\n{grid.to_string()}\n-> {tables_dir / name}.html, .csv\n")


if __name__ == "__main__":
    main()
