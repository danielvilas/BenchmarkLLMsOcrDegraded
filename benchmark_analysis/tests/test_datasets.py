import pandas as pd
import pytest

from benchmark_analysis.io.datasets import (
    build_task_datasets,
    normalise_dataset,
    parse_labels,
    to_binary_flag,
)

COLS = {"id_col": "id", "text_col": "text", "event_col": "ev", "labels_col": "lab", "labels_sep": ";"}


@pytest.mark.parametrize(
    "value, expected",
    [
        (["a", "b"], ["a", "b"]),
        ('["a", "b"]', ["a", "b"]),
        ("['a', 'b']", ["a", "b"]),
        ("a; b", ["a", "b"]),
        (None, []),
        (float("nan"), []),
        ("", []),
    ],
)
def test_parse_labels(value, expected):
    assert parse_labels(value) == expected


def test_to_binary_flag():
    assert to_binary_flag(pd.Series([1, "0", "True", "no"])).tolist() == [1, 0, 1, 0]
    with pytest.raises(ValueError):
        to_binary_flag(pd.Series(["maybe"]))


def test_build_task_datasets():
    raw = pd.DataFrame({"id": [1, 2, 3, 4], "text": list("abcd"),
                        "ev": [1, 0, 1, 0], "lab": ["x;y", None, "x", None]})
    tasks = build_task_datasets(normalise_dataset(raw, COLS))
    assert len(tasks.detection) == 4
    assert tasks.classification["text_id"].tolist() == [1, 3]
    assert tasks.classification["labels"].tolist() == [["x", "y"], ["x"]]


def test_duplicate_ids_rejected():
    raw = pd.DataFrame({"id": [1, 1], "text": ["a", "b"], "ev": [1, 0], "lab": ["x", None]})
    with pytest.raises(ValueError):
        normalise_dataset(raw, COLS)
