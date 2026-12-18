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
- `raw/ciena_results/`: CIENA_LLM output as-is. One folder per **model × task**, each with several JSON files.

Task datasets derived from `raw/dataset/`:
- `detection`: all rows, balanced 50% with event / 50% without event.
- `classification`: subset of detection containing only the rows with the event.
  → Classification IDs must be a subset of detection IDs. Always assert this.

## Folder layout

```
raw/            read-only inputs (never modified)
  dataset/        full_ds.csv, json/, PDF/
  ciena_results/  CIENA_LLM output, one folder per model × task
data/           intermediate artefacts (reproducible from raw/ by the scripts)
  datasets/{detect,classify}/  task datasets built by script 01: full_ds.csv (task rows, only the columns in
                               config `task_columns`), json/ and PDF/ (copies of the raw files of those pages)
  checks/           reports of internal checks
out/            final results, only artefacts that may go in the paper
  metrics/  figures/  tables/
config/config.yaml  paths, column names, models, label catalogue
.venv/          virtual environment, created and managed by the user
benchmark_analysis/       Poetry project (pyproject.toml, poetry.toml, poetry.lock)
  src/benchmark_analysis/   the package, with ALL the logic
    config.py               load_config(), project_path() (finds the repo root via config/config.yaml)
    io/                     datasets.py (source dataset), task_datasets.py (builds the task folders), consistency.py (checks them against raw), ciena.py (CIENA_LLM output)
    metrics/                detection, classification, cascade
    viz/                    plots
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
- **Invalid model outputs**: if a model returns something unparseable or a label outside the catalogue, do NOT drop the row. Keep it with `parse_ok=False`, count it as an error in the metrics, and report the invalid rate per model.
- All code, identifiers, comments, column names and file names in English. Source columns in Spanish are renamed on load.
- Python 3.11+, pandas, scikit-learn. Tests with pytest.

## Pipeline

| Step | Script | Input | Output |
|---|---|---|---|
| 0 | `scripts/00_check_task_datasets.py`, run after step 1 (task `full_ds.csv` columns and rows, json/ and PDF/ files vs. raw) | `raw/dataset/`, `data/datasets/{detect,classify}/` | `data/checks/task_dataset_problems.csv` (header only if all is OK); exit code 1 on problems |
| 1 | `scripts/01_build_task_datasets.py` (`--overwrite` to replace existing folders) | `raw/dataset/` | `data/datasets/{detect,classify}/` |
| 2 | `scripts/02_inspect_ciena_results.py` | `raw/ciena_results/` | `out/tables/ciena_inventory.csv` + JSON schema summary on stdout |
| 3 | parse results (TODO) | JSON + task datasets | `data/predictions/{task}.parquet` (one row per ground-truth row × model) |
| 4 | detection metrics (TODO) | predictions | `out/metrics/detection.csv` |
| 5 | classification metrics (TODO) | predictions | `out/metrics/classification.csv`, `classification_per_label.csv` |
| 6 | cascade analysis (TODO) | predictions | `out/metrics/cascade.csv` |
| 7 | report (TODO) | metrics | `out/figures/`, `out/tables/` |

### Normalised prediction schema (step 3)
- Detection: `row_id, text_id, model, y_true (0/1), y_pred (0/1/NaN), raw_output, parse_ok`
- Classification: `row_id, text_id, model, y_true (list[str]), y_pred (list[str]), raw_output, parse_ok`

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

**Uncertainty**: bootstrap confidence intervals (1000 resamples) for headline metrics;
McNemar's test for pairwise model comparison on detection.

## Source dataset format (`raw/dataset/`)

`full_ds.csv` (comma-separated, UTF-8), 2442 rows: 1221 with event, 1221 without.

| Column | Meaning |
|---|---|
| `file_name` | page ID; matches `json/<file_name>.json` and `PDF/<file_name>.pdf` |
| `has_sequia` | event flag, `True` / `False` |
| `agrocultura` (sic), `ganaderia`, `hidrologia`, `energia` | labels, one `0`/`1` column each: agriculture, livestock, hydrology, energy |
| `news_date` | `DD/MM/YYYY`; the day can be `00` (unknown), so it does not always parse as a date |
| `ubicacion`, `latitud`, `longitud` | place and coordinates; often empty; not used by either task |

`json/<file_name>.json`: schema.org `NewsArticle`; the OCR text is in `articleBody` (empty in 4 files).

The balanced detection split is the whole file; there is no sampling step.

Things to watch:
- **`file_name` is not unique**: 2442 rows but 2397 pages (1176 with event, 1221 without). 44 event pages have
  2–3 rows, often one per location, and in 25 of them the labels differ between rows.
  Counted by page, the balance is 49% / 51%.
- **Events with no label**: 539 of the 1221 event rows have all four labels at 0. They mean
  "drought with none of these impacts", not missing annotation.
- **Rare label**: `energia` has only 23 positive rows, so its F1 (and macro F1) will be noisy.

Decisions:
- **Evaluation unit: the CSV row.** Keep duplicate `file_name` rows; never merge or deduplicate them. `file_name`
  (`text_id`) is therefore not a unique key: use `row_id` (row position in `full_ds.csv`) as the key, and join
  predictions to the ground truth many-to-one on `text_id`.
- **Empty label sets**: if both the true and the predicted set are empty, it is a correct match (Jaccard and
  per-sample F1 = 1). This does not apply to invalid outputs (`parse_ok=False`), which always count as errors.

## CIENA_LLM results format (`raw/ciena_results/`)

> TODO: fill in after running step 2.
> - Folder naming pattern (e.g. `<model>_<task>`):
> - Which JSON files each folder contains and what each holds:
> - Fields for text ID, prediction and raw output:
> - Multiple runs / seeds / prompts per model?

## Current status

- `config/config.yaml` still has placeholder `text_col`, `labels_col` and `labels_sep`. They and the old loader in
  `io/datasets.py` (`normalise_dataset`, `build_task_datasets`, `sanity_report`) are unused and outdated: the labels are
  four 0/1 columns, the text is in the JSON files, and duplicate IDs must be allowed.
- `raw/ciena_results/` is empty, so step 2 has nothing to inspect yet.

## Commands

```bash
# run from the repo root
source .venv/bin/activate                      # required first; created by the user with: python3.12 -m venv .venv
poetry -C benchmark_analysis install           # installs into the active .venv
python scripts/01_build_task_datasets.py       # add --overwrite to replace existing task folders
python scripts/00_check_task_datasets.py
python scripts/02_inspect_ciena_results.py
python -m pytest benchmark_analysis
```
