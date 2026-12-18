import pandas as pd
import pytest

from benchmark_analysis.io.consistency import check_task_files, check_task_rows, expected_rows
from benchmark_analysis.io.task_datasets import build_task_dataset, task_table

RAW = pd.DataFrame({
    "file_name": ["a", "b", "a", "c"],
    "has_sequia": ["True", "False", "True", "False"],
    "agro": ["1", "0", "0", "0"],
    "other": ["x", "y", "z", "w"],
})


def write_raw(raw, names):
    for folder, ext in (("json", ".json"), ("PDF", ".pdf")):
        (raw / folder).mkdir(parents=True, exist_ok=True)
        for n in names:
            (raw / folder / f"{n}{ext}").write_text(n + ext)


def test_task_table():
    det = task_table(RAW, "detection", ["file_name", "has_sequia"], "file_name", "has_sequia")
    assert det.columns.tolist() == ["file_name", "has_sequia"] and len(det) == 4
    cls = task_table(RAW, "classification", ["file_name", "agro"], "file_name", "has_sequia")
    assert cls.values.tolist() == [["a", "1"], ["a", "0"]]
    with pytest.raises(KeyError):
        task_table(RAW, "detection", ["nope"], "file_name", "has_sequia")


def test_build_passes_checks_and_replaces(tmp_path):
    raw, task_dir = tmp_path / "raw", tmp_path / "classify"
    write_raw(raw, ["a", "b", "c"])
    (task_dir / "json").mkdir(parents=True)
    (task_dir / "json" / "stale.json").write_text("old")
    columns = ["file_name", "agro"]
    table = task_table(RAW, "classification", columns, "file_name", "has_sequia")
    build_task_dataset(table, "file_name", raw, task_dir, "full_ds.csv")

    assert sorted(p.name for p in (task_dir / "json").iterdir()) == ["a.json"]
    assert sorted(p.name for p in (task_dir / "PDF").iterdir()) == ["a.pdf"]
    written = pd.read_csv(task_dir / "full_ds.csv", dtype=str, keep_default_na=False)
    rows = expected_rows(RAW, "classification", "file_name", "has_sequia")
    assert check_task_rows(RAW.iloc[rows["csv_line"] - 2].reset_index(drop=True), written, columns).empty
    assert (check_task_files(rows, raw, task_dir)["status"] == "ok").all()


def test_build_missing_raw_file_leaves_target(tmp_path):
    raw, task_dir = tmp_path / "raw", tmp_path / "detect"
    write_raw(raw, ["a"])
    task_dir.mkdir()
    (task_dir / "keep").write_text("")
    table = task_table(RAW, "detection", ["file_name"], "file_name", "has_sequia")
    with pytest.raises(FileNotFoundError):
        build_task_dataset(table, "file_name", raw, task_dir, "full_ds.csv")
    assert (task_dir / "keep").exists()
