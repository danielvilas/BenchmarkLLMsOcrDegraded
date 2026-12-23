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
│   ├── src/benchmark_analysis/ package code (config, io, metrics, viz)
│   └── tests/
├── scripts/                    one script per pipeline step
├── config/config.yaml          paths, column names, models, labels
├── raw/                        read-only inputs
│   ├── dataset/                  full dataset
│   └── ciena_results/            CIENA_LLM output: <task>/<model>-<summary strategy>/
├── data/                       intermediate artefacts (reproducible)
├── out/                        final results (metrics/, figures/, tables/)
└── notebooks/                  exploration
```

## Requirements

- Python 3.12
- [Poetry](https://python-poetry.org/docs/#installation) 2.x (`pipx install poetry`)
- Git (for dependencies installed from git repositories)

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

This installs the package in editable mode.

## Running the pipeline

Scripts live in `scripts/` and are run from the root, with the virtual environment active:

```bash
python scripts/01_build_task_datasets.py    # raw/dataset -> data/datasets/{detect,classify}/ (--overwrite to replace)
python scripts/00_check_task_datasets.py    # checks data/datasets/{detect,classify} against raw/dataset
python scripts/02_inspect_ciena_results.py  # one run folder per model x summary strategy in raw/ciena_results
```

The package finds `config/config.yaml` by searching upwards from the working directory.
To run from elsewhere, set `BENCHMARK_ROOT=/path/to/repo`.

For notebooks, select `.venv` as the kernel in VS Code / Jupyter.

## Data

The source dataset (`raw/dataset/full_ds.csv`, JSON and PDF files) is described in [`Dataset.md`](Dataset.md).


1. Put the full dataset in `raw/dataset/`.
2. Copy the CIENA_LLM output folders, unchanged, into `raw/ciena_results/`.
3. Set the dataset column names in `config/config.yaml`.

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

See `CLAUDE.md` for the full pipeline and metrics.
