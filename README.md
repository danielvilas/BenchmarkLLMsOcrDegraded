# LLM benchmark analysis

Evaluation of CIENA_LLM results on two tasks: event detection (binary) and multi-label classification.

## Project layout

```
.
├── .venv/                      virtual environment, created by you (see Installation)
├── benchmark_analysis/         Poetry project (the Python package)
│   ├── pyproject.toml
│   ├── poetry.toml             Poetry settings
│   ├── poetry.lock
│   ├── src/benchmark_analysis/ package code (config, io, OCR quality, predictions, metrics, tables, viz)
│   └── tests/
├── scripts/                    one script per pipeline step
├── config/config.yaml          paths, column names, models, labels
├── raw/                        read-only inputs
│   ├── dataset/                  full dataset
│   └── ciena_results/            CIENA_LLM output: <task>/<model>-<summary strategy>/
├── data/                       intermediate artefacts (reproducible from raw/, not in git)
│   ├── datasets/                 task datasets: detect/, classify/
│   ├── checks/                   reports of the checks
│   ├── ocr_quality/              OCR and scan quality per page
│   ├── predictions/              prediction tables, invalid outputs
│   └── metrics/                  F1 scores and confusion matrices per run
├── out/                        final results for the paper (metrics/, figures/, tables/)
└── notebooks/                  exploration
```

## Requirements

- Python 3.12
- [Poetry](https://python-poetry.org/docs/#installation) 2.x (`pipx install poetry`)
- Git, and an SSH key with access to `github.com/lcsc/unknown_words_ratio` (installed over SSH)

## Installation

All commands are run **from the repository root**.

### 1. Create the virtual environment

```bash
python3.12 -m venv .venv
```

### 2. Activate it (required)

```bash
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

**Activate it in every new terminal, before any other command in this README.** Poetry installs into the active
environment; if none is active, it creates its own in `benchmark_analysis/.venv/`.

To check, this must print the path of `.venv` in the repository root:

```bash
poetry -C benchmark_analysis env info --path
```

### 3. Install the package and its dependencies

```bash
poetry -C benchmark_analysis install
python -m spacy download es_core_news_md
```

The first command installs the package in editable mode; the second downloads the spaCy model used by step 4
(config `uwr.spacy_model`).

## Data

The source dataset (`raw/dataset/full_ds.csv`, JSON and PDF files) is described in [`Dataset.md`](Dataset.md).
The inputs are not in git. Before running the pipeline:

1. Put the full dataset in `raw/dataset/`: `full_ds.csv`, `json/` and `PDF/`.
2. Copy the CIENA_LLM output folders, unchanged, into `raw/ciena_results/<task>/`, where `<task>` is `detect` or
   `classify`.
3. Check that the column names, models and labels in `config/config.yaml` match those files.

`raw/` is read-only: no script modifies it.

## Running the pipeline

Scripts live in `scripts/` and are run from the root, with the virtual environment active, in numeric order:

```bash
python scripts/01_build_task_datasets.py    # add --overwrite to replace existing task folders
python scripts/02_check_task_datasets.py
python scripts/03_inspect_ciena_results.py
python scripts/04_page_quality.py
python scripts/05_build_predictions.py
python scripts/06_f1_scores.py
python scripts/07_f1_tables.py
python scripts/08_effectiveness_figures.py
```

| Script | What it does | Needs | Writes |
|---|---|---|---|
| `01` | Builds the detection and classification datasets, one row per page | `raw/dataset/` | `data/datasets/{detect,classify}/`, `data/checks/task_dataset_dropped_rows.csv` |
| `02` | Checks the task datasets against the raw dataset | `raw/dataset/`, output of `01` | `data/checks/task_dataset_problems.csv` |
| `03` | Checks that every task has one run folder per model and summary strategy | `raw/ciena_results/` | `data/checks/ciena_run_folders.csv` |
| `04` | Measures the OCR quality (Unknown Words Ratio) and the scan properties of each page | `raw/dataset/` | `data/ocr_quality/page_quality.csv`, `report.md` |
| `05` | Builds one prediction table per task, with the ground truth and every run | `raw/ciena_results/`, output of `01` and `04` | `data/predictions/*.parquet`, `invalid_outputs.csv`, `invalid_rates.csv` |
| `06` | Computes F1, precision and recall per run, with bootstrap confidence intervals, and compares every pair of runs | output of `05` | `data/metrics/*.csv` |
| `07` | Builds the F1 tables for the paper, with confidence intervals | output of `06` | `out/tables/*.html`, `*.csv` |
| `08` | Draws the figures of the effectiveness section: detection confusion matrices and F1 score of each classification label (with and without error bars) | output of `05` and `06` | `out/figures/effectiveness/` (`.eps`, `.pdf`, `.png` and caption of each figure), `data/metrics/detection_confusion.csv` |

- `02` and `03` are checks: no later script reads their reports, but they exit with code 1 if they find a problem.
  Fix it before going on.
- `01` also exits with code 1, without changing anything, if the task folders exist and `--overwrite` is not given.
- `03` and `04` read only `raw/`, so they can run at any point before `05`.
- After changing an input or the config, rerun the affected script and the ones that use its output.
- To put a table in Word, open its HTML file from `out/tables/` in a browser, then copy and paste it.

The package finds `config/config.yaml` by searching upwards from the working directory.
To run from elsewhere, set `BENCHMARK_ROOT=/path/to/repo`.

For notebooks, select `.venv` as the kernel in VS Code / Jupyter.

## Tests

```bash
python -m pytest benchmark_analysis
```

## Managing dependencies

From PyPI:

```bash
poetry -C benchmark_analysis add <package>              # runtime dependency
poetry -C benchmark_analysis add --group dev <package>  # development-only
```

From a git repository:

```bash
# Public repo, pinned to a tag (or a commit hash, or a branch)
poetry -C benchmark_analysis add git+https://github.com/org/repo.git@v1.2.0

# Private repo over SSH (uses your SSH key)
poetry -C benchmark_analysis add git+ssh://git@github.com/org/repo.git@main

# Package in a subdirectory of the repo
poetry -C benchmark_analysis add "git+https://github.com/org/monorepo.git@main#subdirectory=packages/lib"

# Local clone you are developing at the same time (editable)
poetry -C benchmark_analysis add --editable ../path/to/repo
```

Pin git dependencies to a tag or commit for reproducibility; `poetry.lock` records the exact
commit either way. To pull a newer commit of a branch: `poetry -C benchmark_analysis update <package>`.

For private repos over HTTPS, configure credentials once:

```bash
poetry config http-basic.<name> <user> <token>
```

Commit `benchmark_analysis/pyproject.toml` and `benchmark_analysis/poetry.lock`.

The literature behind the methods is in [`References.md`](References.md).

See `CLAUDE.md` for the file formats, evaluation decisions and planned steps (other metrics, cascade analysis, report).
