import pandas as pd
import pytest

from benchmark_analysis.io.consistency import (
    check_file_counts,
    check_task_columns,
    check_task_files,
    check_task_rows,
    expected_rows,
    read_csv_text,
    unexpected_files,
)

DF = pd.DataFrame({"id": ["a", "b", "a"], "ev": [True, False, True]})


def write(base, name, content="x"):
    for folder, ext in (("json", ".json"), ("PDF", ".pdf")):
        (base / folder).mkdir(parents=True, exist_ok=True)
        (base / folder / f"{name}{ext}").write_text(content)


def test_expected_rows():
    assert expected_rows(DF, "detection", "id", "ev")["csv_line"].tolist() == [2, 3, 4]
    events = expected_rows(DF, "classification", "id", "ev")
    assert events["csv_line"].tolist() == [2, 4]
    assert events["text_id"].tolist() == ["a", "a"]
    with pytest.raises(ValueError):
        expected_rows(DF, "other", "id", "ev")


def test_check_task_files_statuses(tmp_path):
    raw, task = tmp_path / "raw", tmp_path / "task"
    for name in ("same", "changed", "only_raw"):
        write(raw, name)
    write(task, "same")
    write(task, "changed", "y")  # same size, different content
    write(task, "only_task")
    ids = ["same", "changed", "only_raw", "only_task", "nowhere", "same"]
    result = check_task_files(pd.DataFrame({"csv_line": range(2, 8), "text_id": ids}), raw, task)
    expected = ["ok", "different", "missing_in_task", "missing_in_raw", "missing_in_both", "ok"]
    for folder in ("json", "PDF"):
        assert result.loc[result["file_type"] == folder, "status"].tolist() == expected


def test_unexpected_files(tmp_path):
    write(tmp_path, "a")
    write(tmp_path, "b")
    (tmp_path / "json" / ".DS_Store").write_text("")
    rows = expected_rows(DF, "classification", "id", "ev")
    assert [p.name for p in unexpected_files(rows, tmp_path)] == ["b.json", "b.pdf"]


COLUMNS = ["file_name", "news_date", "has_sequia"]
RAW = pd.DataFrame({"file_name": ["a", "b", "c"], "news_date": ["1", "2", "3"], "has_sequia": ["True"] * 3})


def test_check_task_columns():
    task = pd.DataFrame(columns=["file_name", "news_date", "ubicacion"])
    result = check_task_columns(task, COLUMNS)
    assert result.values.tolist() == [["missing_column", "has_sequia"], ["extra_column", "ubicacion"]]
    assert check_task_columns(RAW, COLUMNS).empty


def test_check_task_rows_ok():
    assert check_task_rows(RAW, RAW.copy(), COLUMNS).empty


def test_check_task_rows_problems():
    task = RAW.copy()
    task.loc[1, "news_date"] = "x"
    task.loc[2, "file_name"] = "z"
    task = pd.concat([task, RAW.iloc[[0]]], ignore_index=True)
    result = check_task_rows(RAW, task, COLUMNS)
    assert result[["csv_line", "status", "detail"]].values.tolist() == [
        [3, "different_values", "news_date"],
        [4, "wrong_file", "expected c"],
        [5, "extra_row", ""],
    ]
    missing = check_task_rows(RAW, RAW.iloc[:2], COLUMNS)
    assert missing[["csv_line", "text_id", "status"]].values.tolist() == [[4, "c", "missing_row"]]


def test_read_csv_text(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a,b\n01,\n")
    assert read_csv_text(p).values.tolist() == [["01", ""]]


def test_check_file_counts(tmp_path):
    write(tmp_path, "a")
    write(tmp_path, "b")
    (tmp_path / "json" / ".DS_Store").write_text("")  # hidden: not counted
    (tmp_path / "PDF" / "b.pdf").unlink()
    result = check_file_counts(tmp_path, 2)
    assert result.values.tolist() == [["json", 2, 2, "ok"], ["PDF", 1, 2, "count_mismatch"]]
    assert check_file_counts(tmp_path / "missing", 0)["status"].eq("ok").all()
