"""Step 7: paper tables of the F1 scores of step 6, one per task (classification: macro and micro F1).

Rows: models, columns: summary strategies (config order and display labels). Cells: score and its bootstrap
confidence interval, "0.916 [0.904, 0.928]", 3 decimals; best summary strategy of each model (row) in bold in the HTML. Writes to out/tables/effectiveness/, for each table, <name>.html (open in a browser, copy and
paste into Word) and <name>.csv (same values, rounded):
detection_f1, classification_macro_f1, classification_micro_f1.
"""
import pandas as pd

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.tables import grid_html, interval_grid, score_grid

DIGITS = 3


def main() -> None:
    cfg = load_config()
    scores_dir, out_dir = project_path(cfg["paths"]["scores"]), project_path(cfg["paths"]["effectiveness_tables"])
    out_dir.mkdir(parents=True, exist_ok=True)
    detection = pd.read_csv(scores_dir / "detection_f1.csv")
    classification = pd.read_csv(scores_dir / "classification_f1.csv")
    n_det, n_cls = detection["pages"].iloc[0], classification["pages"].iloc[0]
    note = (f"{cfg['evaluation']['confidence_level']:.0%} bootstrap confidence intervals in brackets. Invalid model "
            "outputs count as errors. Highest score of each model in bold.")

    tables = [
        ("detection_f1", detection, "f1",
         f"F1 score of drought detection (positive class: the page reports a drought), {n_det} pages. {note}"),
        ("classification_macro_f1", classification, "macro_f1",
         f"Macro F1 score of drought impact classification (mean over agriculture, livestock, hydrology and "
         f"energy), {n_cls} drought pages. {note}"),
        ("classification_micro_f1", classification, "micro_f1",
         f"Micro F1 score of drought impact classification (all label decisions pooled), {n_cls} drought "
         f"pages. {note}"),
    ]
    for name, scores, value, caption in tables:
        grid = score_grid(scores, value, cfg["models"], cfg["summary_strategies"])
        intervals = interval_grid(scores, value, cfg["models"], cfg["summary_strategies"], DIGITS)
        text = grid.map(f"{{:.{DIGITS}f}}".format) + " " + intervals
        text.to_csv(out_dir / f"{name}.csv")
        (out_dir / f"{name}.html").write_text(
            grid_html(grid, caption, DIGITS, bold="row", intervals=intervals), encoding="utf-8")
        print(f"{caption}\n{text.to_string()}\n"
              f"-> {out_dir / name}.html, .csv\n")


if __name__ == "__main__":
    main()
