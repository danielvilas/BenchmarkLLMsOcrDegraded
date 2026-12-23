import numpy as np
import pandas as pd
import pytest

from benchmark_analysis.metrics.scores import as_errors, classification_scores, detection_confusion, detection_scores


def test_as_errors():
    y_true = np.array([1, 0, 1])
    pred = pd.Series([1, pd.NA, pd.NA], dtype="Int64")
    assert as_errors(y_true, pred).tolist() == [1, 1, 0]


def test_detection_scores():
    table = pd.DataFrame({"y_true": [1, 1, 0, 0],
                          "m-a": pd.array([1, 0, 1, 0], dtype="Int64"),
                          "m-b": pd.array([1, None, None, 0], dtype="Int64")})
    out = detection_scores(table, [("m", "a", "m-a"), ("m", "b", "m-b")]).set_index("run")
    # m-a: TP 1, FN 1, FP 1 -> P = R = F1 = 0.5
    assert out.loc["m-a", ["precision", "recall", "f1"]].tolist() == pytest.approx([0.5, 0.5, 0.5])
    # m-b: invalid on a positive -> FN, on a negative -> FP: TP 1, FN 1, FP 1
    assert out.loc["m-b", ["invalid", "f1"]].tolist() == pytest.approx([2, 0.5])
    assert out.loc["m-a", ["pages", "positives", "invalid"]].tolist() == [4, 2, 0]


def test_detection_confusion():
    table = pd.DataFrame({"y_true": [1, 1, 1, 0, 0],
                          "m-a": pd.array([1, 1, 0, 1, 0], dtype="Int64"),
                          "m-b": pd.array([1, 1, None, None, 0], dtype="Int64"),
                          "m-c": pd.array([1, 1, 1, 1, 1], dtype="Int64")})
    out = detection_confusion(table, [("m", s, f"m-{s}") for s in "abc"]).set_index("run")
    cols = ["tp", "fn", "fp", "tn", "invalid"]
    assert out.loc["m-a", cols].tolist() == [2, 1, 1, 1, 0]
    assert out.loc["m-b", cols].tolist() == [2, 1, 1, 1, 2]  # invalid outputs are errors: 1 FN and 1 FP
    assert out.loc["m-c", cols].tolist() == [3, 0, 2, 0, 0]


def test_classification_scores():
    table = pd.DataFrame({
        "true_a": [1, 1, 0], "true_b": [0, 1, 0],
        "r.a": pd.array([1, 0, None], dtype="Int64"), "r.b": pd.array([0, 1, None], dtype="Int64"),
    })
    overall, per_label = classification_scores(table, [("m", "s", "r")], ["a", "b"])
    # Invalid page 3 (truth a=0, b=0) becomes a=1, b=1: two false positives.
    # a: TP 1, FN 1, FP 1 -> F1 0.5;  b: TP 1, FP 1 -> P 0.5, R 1, F1 2/3
    pl = per_label.set_index("label")
    assert pl.loc["a", ["support", "predicted", "f1"]].tolist() == pytest.approx([2, 2, 0.5])
    assert pl.loc["b", ["precision", "recall", "f1"]].tolist() == pytest.approx([0.5, 1, 2 / 3])
    row = overall.iloc[0]
    assert row["invalid"] == 1 and row["pages"] == 3
    assert row["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    # micro: TP 2, FP 2, FN 1 -> P 0.5, R 2/3, F1 4/7
    assert [row["micro_precision"], row["micro_recall"], row["micro_f1"]] == pytest.approx([0.5, 2 / 3, 4 / 7])
