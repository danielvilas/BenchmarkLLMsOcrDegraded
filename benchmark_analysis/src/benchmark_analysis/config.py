"""Project configuration and path resolution.

The repository root (where config/, raw/, data/ and out/ live) is resolved as:
1. the BENCHMARK_ROOT environment variable, if set;
2. otherwise the first directory, from the current working directory upwards,
   that contains config/config.yaml;
3. otherwise the repository this package's source sits in.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_CONFIG_REL = Path("config") / "config.yaml"


def find_project_root() -> Path:
    if env := os.environ.get("BENCHMARK_ROOT"):
        return Path(env).resolve()
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / _CONFIG_REL).is_file():
            return candidate
    # repo/benchmark_analysis/src/benchmark_analysis/config.py -> repo
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = find_project_root()
CONFIG_PATH = PROJECT_ROOT / _CONFIG_REL


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def project_path(relative: str) -> Path:
    """Resolve a path from config.yaml (relative to the project root)."""
    return PROJECT_ROOT / relative
