import pandas as pd
import pytest

from benchmark_analysis.io.consistency import check_task_files, expected_rows, unexpected_files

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
