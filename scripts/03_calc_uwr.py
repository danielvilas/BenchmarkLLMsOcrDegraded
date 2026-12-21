"""Step 3: Unknown Words Ratio (UWR) of the OCR text of every page in raw/dataset/json.

One row per JSON file (file_name = file name without extension, which also names the PDF), with the
articleBody scored by unknown_words_ratio.UWR (spaCy settings in config `uwr`).
Writes data/ocr_quality/uwr.csv: file_name, uwr, empty_text (text and spaCy docs are not saved).
"""
from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.texts import add_text, page_ids
from benchmark_analysis.ocr_quality import EMPTY_COL, UWR_COL, uwr_table
from unknown_words_ratio import UWR


def main() -> None:
    cfg = load_config()
    id_col, uwr_cfg = cfg["dataset"]["id_col"], cfg["uwr"]
    json_dir = project_path(cfg["paths"]["raw_dataset"]) / "json"

    pages = add_text(page_ids(json_dir, id_col), json_dir, id_col)
    print(f"{len(pages)} pages read from {json_dir}")

    scorer = UWR(spacy_model=uwr_cfg["spacy_model"], n_process=uwr_cfg["n_process"], batch_size=uwr_cfg["batch_size"])
    table = uwr_table(pages, scorer, id_col)

    out = project_path(cfg["paths"]["ocr_quality"]) / "uwr.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    print(f"\nUWR ({uwr_cfg['spacy_model']}):\n{table.loc[~table[EMPTY_COL], UWR_COL].describe().to_string()}")
    print(f"Empty texts (UWR 0.0 given by the library): {table[EMPTY_COL].sum()}")
    print(f"-> {out}")


if __name__ == "__main__":  # required: spaCy n_process > 1 starts worker processes
    main()
