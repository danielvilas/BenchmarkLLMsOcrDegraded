# CLAUDE.md — LLM benchmark analysis

## Project context

We analyse the results of an LLM benchmark that has **already been run** with the `CIENA_LLM` library.
No models are run here: the work is loading, normalising, evaluating and comparing results.

The source documents are PDFs from a digital newspaper archive (*Hoy* and *Extremadura*, in Spanish).
Each PDF is **one page** of a published issue, with an image layer (the scan) and a text layer (the OCR output).
The models received the OCR text, which is often degraded, and not the image.
The event of interest is **drought** (`sequía`), and the labels are its impact types.

### Tasks
1. **Detection (binary)**: does the page report a drought? (yes / no)
2. **Multi-label classification**: for pages that DO report a drought, which impact types are mentioned?
   Labels: agriculture, livestock, hydrology, energy. A page may have several, or none.

### Data
- `raw/dataset/`: the full source dataset (format details in "Source dataset format" below).
  - `full_ds.csv`: ground truth for both tasks (event flag and labels). It does not contain the text.
  - `json/`: one JSON per page with the OCR text; this is the input format CIENA_LLM needs.
  - `PDF/`: the original page PDFs, for reference and manual checks.
- `raw/ciena_results/`: CIENA_LLM output as-is. One folder per **task × model × summary strategy** (see "CIENA_LLM results format").

Task datasets derived from `raw/dataset/`:
- `detection`: all rows, balanced (49% with event / 51% without, one row per page).
- `classification`: subset of detection containing only the rows with the event.
- In both, **one row per page**: the raw rows of a page are merged, with the union of their labels (see "Decisions" below).
  → Classification IDs must be a subset of detection IDs. Always assert this.

## Folder layout

```
raw/            read-only inputs (never modified)
  dataset/        full_ds.csv, json/, PDF/
  ciena_results/  CIENA_LLM output: <task folder>/<model>-<summary strategy>/
data/           intermediate artefacts (reproducible from raw/ by the scripts)
  datasets/{detect,classify}/  task datasets built by script 01: full_ds.csv (task rows, only the columns in
                               config `task_columns`), json/ and PDF/ (copies of the raw files of those pages)
  checks/           reports of internal checks; task_dataset_dropped_rows.csv: rows script 01 left out
  ocr_quality/      page_quality.csv (UWR and image layer per page) and report.md, by script 04
  metrics/          F1 scores per run (script 06): detection_f1.csv, classification_f1.csv, classification_f1_per_label.csv, f1_differences.csv; detection_confusion.csv (script 08); strategy_differences.csv (script 09)
  predictions/      detection.parquet, classification.parquet (page x run columns), classification_onehot.parquet, invalid_outputs.csv and invalid_rates.csv, by script 05
out/            final results, only artefacts that may go in the paper
  metrics/  figures/  tables/
  figures/ and tables/ have one folder per section of the paper: effectiveness/ (figures: script 08, tables: script 07), summary_strategies/ (figures and tables: script 09)
config/config.yaml  paths, column names, models, label catalogue
.venv/          virtual environment, created and managed by the user
benchmark_analysis/       Poetry project (pyproject.toml, poetry.toml, poetry.lock)
  src/benchmark_analysis/   the package, with ALL the logic
    config.py               load_config(), project_path() (finds the repo root via config/config.yaml)
    io/                     datasets.py (source dataset), texts.py (OCR text of the JSON files), pdf_images.py (image layer of the PDFs), task_datasets.py (builds the task folders), consistency.py (checks them against raw), ciena.py (CIENA_LLM output)
    ocr_quality.py          UWR (Unknown Words Ratio) of the page texts, page quality report
    predictions.py          prediction tables: parse CIENA_LLM outputs, join ground truth and UWR
    tables.py               paper tables: models x summary strategies grid (scores, or differences from the baseline), HTML for Word
    metrics/                scores.py (F1, precision, recall, detection confusion matrix per run), bootstrap.py (confidence intervals, differences between runs); later: other metrics, cascade
    viz/                    style.py (Springer figure style, saving), confusion.py (detection confusion matrices figure), label_scores.py (F1 per label figure), strategy_differences.py (summary strategies vs. no-summary figure)
  tests/                    pytest, mirrors the package structure
scripts/        (at repo root) one numbered script per pipeline step, thin orchestration only
notebooks/      exploration only
```

## Rules

- **`raw/` is read-only.** Never modify, rename or delete anything in it.
- Everything the scripts write to `data/` must be reproducible from `raw/`.
- `out/` holds only artefacts that may go in the scientific paper. Internal checks, inventories and other intermediate files go in `data/`.
- Paths, column names, model list and labels come from `config/config.yaml`; never hardcode paths.
- All logic lives in the `benchmark_analysis` package; `scripts/` only orchestrate (load config → call package functions → save/print). Scripts import from the package, never from each other.
- Package functions take and return DataFrames/paths and do no printing; printing belongs in scripts.
- New package code gets a test in `benchmark_analysis/tests/`.
- If notebook code is used twice, move it into the package.
- All commands run from the repo root with the root `.venv` **activated first** (`source .venv/bin/activate`).
  The user creates and manages `.venv`: never create, recreate or delete it, and never let Poetry create its own.
  If it is missing, ask the user. Poetry commands target the project with `-C benchmark_analysis`;
  scripts and pytest run directly with `python`.
- Dependencies are managed only with Poetry (`poetry -C benchmark_analysis add ...`, `--group dev` for dev tools),
  including git dependencies (`add git+https://...@<tag>`); never `pip install` into the venv.
  Pin git dependencies to a tag or commit.
- **Invalid model outputs**: if a model returns something unparseable or a label outside the catalogue, do NOT drop the page. Keep it as a null cell in the run's column (reason in `data/predictions/invalid_outputs.csv`), count it as an error in the metrics, and report the invalid rate per model.
- All code, identifiers, comments, column names and file names in English. Source columns in Spanish are renamed on load.
- Python 3.11+, pandas, scikit-learn. Tests with pytest.

## Pipeline

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `scripts/01_build_task_datasets.py` (`--overwrite` to replace existing folders) | `raw/dataset/` | `data/datasets/{detect,classify}/`, `data/checks/task_dataset_dropped_rows.csv` |
| 2 | `scripts/02_check_task_datasets.py` (task `full_ds.csv` columns and rows, json/ and PDF/ files vs. raw, number of files = number of instances) | `raw/dataset/`, `data/datasets/{detect,classify}/` | `data/checks/task_dataset_problems.csv` (header only if all is OK); exit code 1 on problems |
| 3 | `scripts/03_inspect_ciena_results.py` (one run folder per model × summary strategy in every task) | `raw/ciena_results/` | `data/checks/ciena_run_folders.csv`; exit code 1 on missing or unexpected folders |
| 4 | `scripts/04_page_quality.py`: UWR (Unknown Words Ratio, library `unknown_words_ratio`, config `uwr`) of each page's OCR text, and its PDF image layer (format, pixels, effective dpi, colour mode and depth, producer, digitization year = PDF creation year) | `raw/dataset/json/`, `raw/dataset/PDF/` | `data/ocr_quality/page_quality.csv` (one row per page), `data/ocr_quality/report.md` (papers compared, then per paper: UWR, image size and dpi, UWR by decade and image properties) |
| 5 | `scripts/05_build_predictions.py` (one table per task; invalid outputs are null cells) | `data/datasets/`, `raw/ciena_results/`, `data/ocr_quality/page_quality.csv` | `data/predictions/{detection,classification}.parquet` (one row per page, one column per run), `classification_onehot.parquet`, `invalid_outputs.csv`, `invalid_rates.csv` |
| 6 | `scripts/06_f1_scores.py` (F1 with precision and recall per run, with bootstrap confidence intervals; differences between runs; invalid outputs scored as the wrong answer) | `data/predictions/detection.parquet`, `classification_onehot.parquet` | `data/metrics/detection_f1.csv`, `classification_f1.csv` (micro and macro), `classification_f1_per_label.csv`, `f1_differences.csv` |
| 7 | `scripts/07_f1_tables.py` (paper tables: models in rows, summary strategies in columns, config display labels; cells: score with its confidence interval, 3 decimals; best summary strategy of each model in bold) | `data/metrics/detection_f1.csv`, `classification_f1.csv` | `out/tables/effectiveness/{detection_f1,classification_macro_f1,classification_micro_f1}.{html,csv}`; the HTML is opened in a browser and pasted into Word |
| 8 | `scripts/08_effectiveness_figures.py` (figures of the paper's effectiveness section. `detection_confusion`: one confusion matrix per run, models in rows, summary strategies in columns, each with a letter; cells: pages and % of the actual class; invalid outputs as errors. `classification_label_f1`: 2 x 2 bar charts, one per classification label, one bar per run named `<model>-<summary strategy>`; `classification_label_f1_ci`: the same with the confidence intervals as error bars) | `data/predictions/detection.parquet`, `data/metrics/classification_f1_per_label.csv` | `out/figures/effectiveness/{detection_confusion,classification_label_f1,classification_label_f1_ci}.{eps,pdf,png}` and `_caption.txt`; `data/metrics/detection_confusion.csv` (counts and letter per run) |
| 9 | `scripts/09_summary_strategies.py` (figures and tables of the paper's summary strategies section, one of each per score: F1 difference of `summary` and `summary-expert` from the config `baseline_strategy`, `no-summary` = 0, of the same model; positive = the summary helps; bars with the paired bootstrap interval of the difference, column with the baseline F1. Classification: micro F1, and macro F1 in its own figure. Tables: baseline score, then difference and interval of the other strategies. Significance is not shown) | `data/metrics/f1_differences.csv` | `out/figures/summary_strategies/{detection,classification,classification_macro}_strategy_difference.{eps,pdf,png}` and `_caption.txt`; `out/tables/summary_strategies/` same names, `.{html,csv}`; `data/metrics/strategy_differences.csv` (the differences, with their significance) |
| 10 | other metrics (TODO): accuracy, MCC, Hamming loss, exact match, Jaccard, McNemar | predictions | `out/metrics/` |
| 11 | cascade analysis (TODO) | predictions | `out/metrics/cascade.csv` |
| 12 | report (TODO) | metrics | `out/figures/`, `out/tables/` |

### F1 scores (step 6)
- Invalid outputs count as errors: detection scores them as the opposite of the truth (FN on event pages, FP
  otherwise); classification scores every label as the opposite of the truth (an empty prediction would be wrongly
  counted correct on pages with no labels).
- Detection: precision, recall, F1 of the positive class. Classification: micro and macro (unweighted mean over the
  4 labels) precision, recall, F1, and per label with `support` (true pages) and `predicted` pages.
- **Paired cluster bootstrap** (`metrics/bootstrap.py`, config `evaluation`: resamples, seed, confidence level): whole
  issues (`file_name` up to `_page_`; a monthly PDF is one issue) are resampled with replacement, because pages of
  the same issue are not independent; every run uses the same resamples. Each score has a percentile interval,
  `<score>_low` and `<score>_high`.
- `f1_differences.csv`: every pair of runs (153) for `score` = `detection_f1`, `classification_micro_f1`,
  `classification_macro_f1`: difference a - b, its interval, two-sided bootstrap `p_value`, `p_holm` (Holm, over the
  pairs of that score) and `significant`. Judge differences with this file, not by whether two intervals overlap.
- Every row of the score files has `model, summary_strategy` (config keys), `model_label, strategy_label` (config display labels) and
  `run` (column name in the prediction tables).

### Prediction tables (step 5)
One row per page (key `file_name`), in the task dataset's order: `file_name`, `uwr`, `empty_text` (step 4), `y_true`,
then **one column per CIENA_LLM run**, named `<model>-<summary strategy>` (config keys, as the run folder; use the
config `label` fields for display), in config order (models, then summary strategies).
- Detection: `y_true` int 0/1; run columns Int64 0/1.
- Classification: `y_true` and run columns hold the list of label names (English names of config `label_info`:
  agriculture, livestock, hydrology, energy), `[]` for no labels. Read back from Parquet they are numpy arrays.
- Classification one-hot (`classification_onehot.parquet`, derived from the list table): `file_name, uwr, empty_text`,
  `true_<label>` (int 0/1), then `<run>.<label>` (Int64 0/1) per run and label, in config order; an invalid
  output is null in all four columns of its run.
- A run cell is **null** where the output is invalid; it counts as an error in the metrics (never dropped). An output
  is invalid if the page is missing from `summary.csv`, CIENA_LLM excluded it or recorded a parsing error for it, or
  it is not a dict with exactly the expected keys, all boolean (a label outside the catalogue makes the whole output
  invalid). The reasons and raw outputs are in `invalid_outputs.csv` (`task, file_name, model, summary_strategy,
  parse_error, raw_output`), the rates per run in `invalid_rates.csv`. Current runs: 12 invalid in detection,
  30 in classification (mostly deepseek).

## Metrics

**Detection** (balanced dataset, so accuracy is meaningful but not enough):
accuracy, precision, recall, F1 (positive class), MCC, confusion matrix, invalid-output rate.

**Multi-label classification**:
micro and macro F1, micro and macro precision/recall, Hamming loss, exact match (subset accuracy),
sample-averaged Jaccard, per-label F1 with support, mean predicted vs. true label cardinality.

**Cascade (detection → classification)**:
Classification was run on all ground-truth event pages, whatever the model answered in detection ("oracle" setting). Also compute end-to-end
performance: an event page the model failed to detect counts as a failed classification.
Compare oracle vs. end-to-end metrics per model.

**Uncertainty**: paired cluster bootstrap by issue (10,000 resamples, step 6) for F1, precision and recall;
McNemar's test for pairwise model comparison on detection.

## Source dataset format (`raw/dataset/`)

Full description for humans in `Dataset.md`; keep it in sync when the dataset facts below change.


`full_ds.csv` (comma-separated, UTF-8), 2442 rows: 1221 with event, 1221 without.

| Column | Meaning |
|---|---|
| `file_name` | page ID; matches `json/<file_name>.json` and `PDF/<file_name>.pdf` |
| `has_sequia` | event flag, `True` / `False` |
| `agrocultura` (sic), `ganaderia`, `hidrologia`, `energia` | labels, one `0`/`1` column each: agriculture, livestock, hydrology, energy |
| `news_date` | `DD/MM/YYYY`; **not used**: transcription errors (see below). Use `publication_date` instead |
| `ubicacion`, `latitud`, `longitud` | place and coordinates; often empty; not used by either task |

`publication_date` is not in the raw CSV: script 01 derives it from the issue date in `file_name`
(`<paper>_YYYY_MM_DD_page_NNNN[_EDITION]`), written as `DD/MM/YYYY`. Day `00` means the page comes from a **monthly PDF**
(a whole month in one file), so there is no single day: 76 rows (*Hoy*, 1935, 1936 and 1939).

`json/<file_name>.json`: schema.org `NewsArticle`; the OCR text is in `articleBody` (empty in 4 files).

`PDF/<file_name>.pdf`: one page; the scan is one image covering the whole page (one page has two), drawn directly or
inside a form XObject (PDFlib pages). JPEG (1937 pages, gray or RGB 8 bits per component), CCITT bilevel (459) or
JPEG 2000 (1). Effective resolution 150 dpi (2212), 300 dpi (184) or 100 dpi (1); the JFIF header always says 150.
The PDF creation date (2006–2011) is the only digitization date; 646 pages lack it (645 re-saved by `pypdf`, one with
year 0000). Details per page in `data/ocr_quality/page_quality.csv` (step 4).

The balanced detection split is the whole file; there is no sampling step.

Things to watch:
- **`file_name` is not unique**: 2442 rows but 2397 pages (1176 with event, 1221 without). 44 event pages have
  2–3 rows, usually one per location, with the impacts reported for that location; in 25 of them the labels
  differ between rows. Counted by page, the balance is 49% / 51%. Script 01 merges them (see "Decisions").
- **Events with no label**: 539 of the 1221 event rows (510 of the 1176 event pages) have all four labels at 0. They mean
  "drought with none of these impacts", not missing annotation.
- **`news_date` is unreliable** (`notebooks/raw_dates.ipynb`): 2 rows are `-`, 30 are later than the publication
  date (month or day mistyped, e.g. Aug 1989 written as October) and 23 earlier (2 with 1984 for 1989).
  All are event rows. Formats and dates are otherwise valid.
- **Rare label**: `energia` has only 23 positive pages, so its F1 (and macro F1) will be noisy.

Decisions:
- **Evaluation unit: the page.** Each task `full_ds.csv` has one row per page, so `file_name` (`text_id`) is the key.
  The raw labels of a row are the impacts reported for its location, but the model reads the whole page and gives one
  answer per page, so it should find every impact on the page: script 01 merges the raw rows of a page into the first
  one, with the **union of their labels** (config `labels`). Every other task column must be equal across the page's
  rows (script 01 fails otherwise). The per-location annotation (`ubicacion`) is not evaluated.
  The merged rows are listed in `data/checks/task_dataset_dropped_rows.csv` (`reason`: `identical` or
  `labels_merged`) and analysed in `notebooks/duplicate_rows.ipynb`.
  Result: detection 2397 pages (1176 with event, 1221 without); classification 1176 pages, 25 of them with labels
  merged from rows that differed (in 16, one row had no labels).
- **Date: `publication_date`**, derived from `file_name`, replaces `news_date` in the task datasets.
- **Empty label sets**: if both the true and the predicted set are empty, it is a correct match (Jaccard and
  per-sample F1 = 1). This does not apply to invalid outputs (null run cells, not `[]`), which always count as errors.

## CIENA_LLM results format (`raw/ciena_results/`)

- Layout: `<task folder>/<model>-<summary strategy>/`, task folders `detect/` and `classify/` (config `task_folders`).
- **6 models × 3 summary strategies = 18 runs per task.** Keys, LLMs and display labels in config `models` and
  `summary_strategies`; use the `label` fields for anything shown in the paper, never the folder names.

  | Model key | LLM (`llm.name` in `ciena_config.yaml`) |
  |---|---|
  | `bestf1` | qwen2.5:72b-instruct-q4_K_M |
  | `bestf13` | qwen3:32b |
  | `deepseek` | deepseek-r1:8b |
  | `efficient` | qwen2.5:7b-instruct-q4_K_M |
  | `efficient3` | qwen3:8b |
  | `fastest` | qwen2.5:3b-instruct-q4_K_M |

- Summary strategies differ only in `steps.summarization`: `no-summary` (disabled), `summary` (enabled, prompt
  language `en`), `summary-expert` (enabled, prompt language `en-expert`). Detection and classification runs differ in
  `extraction_task` (`event` / `impact`). All runs: temperature 0, seed 42, context 32768, CoT extraction prompt.
- Files in each run folder: `ciena_config.yaml`, `summary.csv`, `execution_times.json`, `parsing_errors.json`,
  `excluded_problematic_articles.csv`; some runs also have `slurm/` (job logs).
- `summary.csv`: one row per page (2397 in detection runs, 1176 in classification runs). Page ID = stem of
  `article_filename` (`./data/datasets/full_ds/<task>/json/<file_name>.json`). The answer is
  `article_extracted_data`, a Python dict literal: detection `{'drought': True}`; classification
  `{'agriculture': ..., 'livestock': ..., 'hydrological_resources': ..., 'energy': ...}` (keys in config
  `label_info`, `ciena_detection_key`). When CIENA_LLM could not parse the model's answer, the values are `None`.
- `parsing_errors.json`: `{total, extraction: {total, parsing_errors}, response_parsing: {total, parsing_errors}}`,
  `parsing_errors` maps the article path to `{exception: <message with the model's answer>}`. Every page listed
  there is in `summary.csv` with `None` values.
- `excluded_problematic_articles.csv`: `filename,reason`; empty in all current runs.

## Current status

- `config/config.yaml` still has placeholder `text_col`, `labels_col` and `labels_sep`. They and the old loader in
  `io/datasets.py` (`normalise_dataset`, `build_task_datasets`, `sanity_report`) are unused and outdated: the labels are
  four 0/1 columns, the text is in the JSON files, and duplicate IDs must be allowed.
- `io/ciena.py`: `inventory`, `schema_examples` and `json_schema` are from the first version of step 3 and unused.

## Commands

```bash
# run from the repo root
source .venv/bin/activate                      # required first; created by the user with: python3.12 -m venv .venv
poetry -C benchmark_analysis install           # installs into the active .venv
python scripts/01_build_task_datasets.py       # add --overwrite to replace existing task folders
python scripts/02_check_task_datasets.py
python scripts/03_inspect_ciena_results.py
python scripts/04_page_quality.py
python scripts/05_build_predictions.py
python scripts/06_f1_scores.py
python scripts/07_f1_tables.py
python scripts/08_effectiveness_figures.py
python scripts/09_summary_strategies.py
python -m pytest benchmark_analysis
```
