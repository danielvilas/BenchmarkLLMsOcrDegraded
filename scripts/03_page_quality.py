"""Step 3: quality of every page in raw/dataset: OCR text (UWR) and image layer of the PDF.

One row per JSON file (file_name = file name without extension, which also names the PDF):
- uwr, empty_text: Unknown Words Ratio of the articleBody, from unknown_words_ratio.UWR (spaCy settings
  in config `uwr`);
- image_format, width_px, height_px, dpi, color_mode, bits_per_component, bits_per_pixel, n_images,
  pdf_producer, digitization_year: the scan in PDF/<file_name>.pdf (see benchmark_analysis.io.pdf_images).
Writes data/ocr_quality/page_quality.csv and data/ocr_quality/report.md (also printed).
"""
import logging

from benchmark_analysis.config import load_config, project_path
from benchmark_analysis.io.pdf_images import image_layer_table
from benchmark_analysis.io.texts import add_text, page_ids
from benchmark_analysis.ocr_quality import quality_report, uwr_table
from unknown_words_ratio import UWR


def main() -> None:
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # warnings on harmless xref errors in some PDFs
    cfg = load_config()
    id_col, uwr_cfg = cfg["dataset"]["id_col"], cfg["uwr"]
    raw = project_path(cfg["paths"]["raw_dataset"])
    json_dir, pdf_dir = raw / "json", raw / "PDF"

    pages = add_text(page_ids(json_dir, id_col), json_dir, id_col)
    print(f"{len(pages)} pages read from {json_dir}")

    print(f"Reading the image layer of {len(pages)} PDFs in {pdf_dir} ...")
    images = image_layer_table(pages, pdf_dir, id_col)

    scorer = UWR(spacy_model=uwr_cfg["spacy_model"], n_process=uwr_cfg["n_process"], batch_size=uwr_cfg["batch_size"])
    table = uwr_table(pages, scorer, id_col).merge(images, on=id_col, how="left", validate="one_to_one")

    out_dir = project_path(cfg["paths"]["ocr_quality"])
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "page_quality.csv", index=False)
    report = quality_report(table, id_col, uwr_cfg["spacy_model"])
    (out_dir / "report.md").write_text(report + "\n", encoding="utf-8")

    print(f"\n{report}\n\n-> {out_dir / 'page_quality.csv'}\n-> {out_dir / 'report.md'}")


if __name__ == "__main__":  # required: spaCy n_process > 1 starts worker processes
    main()
