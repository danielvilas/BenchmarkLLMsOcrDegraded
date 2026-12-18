import pandas as pd
import pytest

from benchmark_analysis.io.consistency import check_task_files, check_task_rows, expected_rows
from benchmark_analysis.io.task_datasets import add_publication_date, build_task_dataset, dropped_rows, task_table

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


def test_add_publication_date():
    df = pd.DataFrame({"f": ["hoy_1980_10_07_page_0001_MER", "extremadura_1923_09_18_page_0001", "hoy_1935_04_00_page_0117"]})
    assert add_publication_date(df, "f")["publication_date"].tolist() == ["07/10/1980", "18/09/1923", "00/04/1935"]
    with pytest.raises(ValueError):
        add_publication_date(pd.DataFrame({"f": ["no_date"]}), "f")


def test_publication_date_merges_rows_differing_only_in_news_date():
    raw = pd.DataFrame({"f": ["hoy_1980_10_07_page_0001", "hoy_1980_10_07_page_0001"],
                        "ev": ["True", "True"], "news_date": ["07/10/1980", "12/10/1980"]})
    table = task_table(raw, "detection", ["f", "publication_date"], "f", "ev")
    assert table.values.tolist() == [["hoy_1980_10_07_page_0001", "07/10/1980"]]
    out = dropped_rows(raw, "detection", ["f", "publication_date"], "f", "ev")
    assert out[["raw_line", "news_date", "publication_date"]].values.tolist() == [[3, "12/10/1980", "07/10/1980"]]


def test_task_table():
    det = task_table(RAW, "detection", ["file_name", "has_sequia"], "file_name", "has_sequia")
    assert det.columns.tolist() == ["file_name", "has_sequia"]
    assert det["file_name"].tolist() == ["a", "b", "c"]  # the two "a" rows differ only in dropped columns
    with pytest.raises(KeyError):
        task_table(RAW, "detection", ["nope"], "file_name", "has_sequia")


def test_task_table_merges_labels_per_page():
    raw = RAW.assign(hid=["0", "0", "1", "0"])  # "a": agro on its first row, hid on its second
    cls = task_table(raw, "classification", ["file_name", "agro", "hid"], "file_name", "has_sequia", ["agro", "hid"])
    assert cls.values.tolist() == [["a", "1", "1"]]
    # without the label catalogue the label columns must match, as any other column
    with pytest.raises(ValueError):
        task_table(raw, "classification", ["file_name", "agro"], "file_name", "has_sequia")


def test_task_table_rejects_conflicts_and_bad_labels():
    raw = RAW.assign(pub=["d1", "d2", "d3", "d4"])  # the two "a" rows have different dates
    with pytest.raises(ValueError, match="different"):
        task_table(raw, "detection", ["file_name", "pub"], "file_name", "has_sequia")
    with pytest.raises(ValueError, match="label values"):
        task_table(RAW.assign(agro=["1", "0", "x", "0"]), "classification", ["file_name", "agro"],
                   "file_name", "has_sequia", ["agro"])


def test_dropped_rows():
    out = dropped_rows(RAW, "detection", ["file_name", "has_sequia"], "file_name", "has_sequia")
    # raw line 4 (second "a") is merged into raw line 2, task line 2
    assert out.columns.tolist()[:5] == ["task", "raw_line", "kept_raw_line", "kept_task_line", "reason"]
    assert out[["raw_line", "kept_raw_line", "kept_task_line", "reason", "other"]].values.tolist() == [
        [4, 2, 2, "identical", "z"]]
    cls = dropped_rows(RAW, "classification", ["file_name", "agro"], "file_name", "has_sequia", ["agro"])
    assert cls[["raw_line", "reason", "agro"]].values.tolist() == [[4, "labels_merged", "0"]]  # raw value kept
    raw = pd.concat([RAW, RAW.iloc[[3]]], ignore_index=True)  # second "c": raw line 6, kept at task line 4 (after a, b)
    out = dropped_rows(raw, "detection", ["file_name"], "file_name", "has_sequia")
    assert out[["raw_line", "kept_raw_line", "kept_task_line"]].values.tolist() == [[4, 2, 2], [6, 5, 4]]


def test_build_passes_checks_and_replaces(tmp_path):
    raw, task_dir = tmp_path / "raw", tmp_path / "classify"
    write_raw(raw, ["a", "b", "c"])
    (task_dir / "json").mkdir(parents=True)
    (task_dir / "json" / "stale.json").write_text("old")
    columns = ["file_name", "agro"]
    table = task_table(RAW, "classification", columns, "file_name", "has_sequia", ["agro"])
    build_task_dataset(table, "file_name", raw, task_dir, "full_ds.csv")

    assert sorted(p.name for p in (task_dir / "json").iterdir()) == ["a.json"]
    assert sorted(p.name for p in (task_dir / "PDF").iterdir()) == ["a.pdf"]
    written = pd.read_csv(task_dir / "full_ds.csv", dtype=str, keep_default_na=False)
    rows = expected_rows(RAW, "classification", "file_name", "has_sequia")
    assert written.values.tolist() == [["a", "1"]]
    assert check_task_rows(table, written, columns).empty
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
