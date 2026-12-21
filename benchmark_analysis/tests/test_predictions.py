import pandas as pd
import pytest

from benchmark_analysis.predictions import (
    check_subset, classification_truth, detection_truth, invalid_rates, onehot_table, parse_output,
    prediction_table,
    run_predictions)

KEYS = ["agriculture", "hydrological_resources"]


@pytest.mark.parametrize("raw, reason", [
    (None, "no output"), ("", "no output"), ("not a dict {", "unparseable output"), ("[True]", "output is not a dict"),
    ("{'agriculture': True}", "missing keys ['hydrological_resources']"),
    ("{'agriculture': True, 'hydrological_resources': False, 'fire': True}", "unexpected keys ['fire']"),
    ("{'agriculture': None, 'hydrological_resources': False}", "non-boolean values for ['agriculture']"),
    ("{'agriculture': 'partial', 'hydrological_resources': False}", "non-boolean values for ['agriculture']"),
])
def test_parse_output_invalid(raw, reason):
    assert parse_output(raw, KEYS) == (None, reason)


def test_parse_output_valid():
    assert parse_output("{'hydrological_resources': False, 'agriculture': True}", KEYS) == (
        {"agriculture": True, "hydrological_resources": False}, None)


def run_frame(rows):
    """read_run-like frame: (id, raw_output, ciena_error, excluded_reason)."""
    return pd.DataFrame(rows, columns=["file_name", "raw_output", "ciena_error", "excluded_reason"])


def test_run_predictions():
    run = run_frame([
        ("b", "{'drought': False}", None, None),
        ("a", "{'drought': True}", None, None),
        ("c", "{'drought': None}", "response_parsing: Invalid json", None),
        ("d", None, None, "too long"),
        ("x", "{'drought': True}", None, None),  # not a task page: ignored
    ])
    out = run_predictions(pd.Series(["a", "b", "c", "d", "e"]), run, {"drought": "y_pred"})
    assert out["file_name"].tolist() == ["a", "b", "c", "d", "e"]
    assert out["y_pred"].tolist()[:2] == [1, 0] and out["y_pred"].iloc[2:].isna().all()
    assert str(out["y_pred"].dtype) == "Int64"
    assert out["parse_ok"].tolist() == [True, True, False, False, False]
    assert out["parse_error"].iloc[2].startswith("CIENA_LLM parsing error (response_parsing")
    assert out["parse_error"].iloc[3] == "excluded by CIENA_LLM: too long"
    assert out["parse_error"].iloc[4] == "page not in the run output"
    assert out["raw_output"].iloc[0] == "{'drought': True}"


def test_truth():
    det = detection_truth(pd.DataFrame({"f": ["a", "b"], "ev": ["True", "False"]}), "f", "ev")
    assert det.values.tolist() == [["a", 1], ["b", 0]]
    with pytest.raises(ValueError):
        detection_truth(pd.DataFrame({"f": ["a"], "ev": ["maybe"]}), "f", "ev")
    cls = classification_truth(
        pd.DataFrame({"f": ["a", "b"], "agrocultura": ["1", "0"], "hidrologia": ["1", "0"]}), "f",
        {"agrocultura": "agriculture", "hidrologia": "hydrology"})
    assert cls.columns.tolist() == ["f", "y_true"]
    assert cls["y_true"].tolist() == [["agriculture", "hydrology"], []]
    with pytest.raises(ValueError):
        classification_truth(pd.DataFrame({"f": ["a"], "agrocultura": ["2"]}), "f", {"agrocultura": "agriculture"})

QUALITY = pd.DataFrame({"file_name": ["a", "b"], "uwr": [0.1, 0.4], "empty_text": [False, False],
                        "dpi": [150, 300]})


def test_detection_table_and_invalid_rates():
    truth = pd.DataFrame({"file_name": ["b", "a"], "y_true": [0, 1]})
    runs = [("m1", "s", run_frame([("a", "{'drought': True}", None, None), ("b", "{'drought': True}", None, None)])),
            ("m2", "s", run_frame([("a", "{'drought': None}", "err", None), ("b", "{'drought': False}", None, None)]))]
    table, invalid = prediction_table(truth, runs, {"drought": "y_pred"}, QUALITY)
    assert table.columns.tolist() == ["file_name", "uwr", "empty_text", "y_true", "m1-s", "m2-s"]
    assert table["file_name"].tolist() == ["b", "a"]  # order of truth
    assert table["uwr"].tolist() == [0.4, 0.1]
    assert table["m1-s"].tolist() == [1, 1] and str(table["m1-s"].dtype) == "Int64"
    assert table["m2-s"].iloc[0] == 0 and pd.isna(table["m2-s"].iloc[1])
    assert invalid.columns.tolist() == ["file_name", "model", "summary_strategy", "parse_error", "raw_output"]
    assert invalid[["file_name", "model"]].values.tolist() == [["a", "m2"]]
    assert invalid["raw_output"].iloc[0] == "{'drought': None}"
    rates = invalid_rates(table, [("m1", "s"), ("m2", "s")])
    assert rates.values.tolist() == [["m1", "s", 2, 0, 0.0], ["m2", "s", 2, 1, 0.5]]


def test_classification_table():
    truth = pd.DataFrame({"file_name": ["a", "b"], "y_true": [["agriculture"], []]})
    outputs = {"agriculture": "agriculture", "hydrological_resources": "hydrology"}
    run = run_frame([
        ("a", "{'agriculture': True, 'hydrological_resources': True}", None, None),
        ("b", "{'agriculture': False, 'hydrological_resources': False, 'fire': True}", None, None),
    ])
    table, invalid = prediction_table(truth, [("m", "s", run)], outputs, QUALITY, multilabel=True)
    assert table.columns.tolist() == ["file_name", "uwr", "empty_text", "y_true", "m-s"]
    assert table["m-s"].iloc[0] == ["agriculture", "hydrology"]
    assert table["m-s"].iloc[1] is None  # invalid: label outside the catalogue
    assert invalid["parse_error"].tolist() == ["unexpected keys ['fire']"]
    run_ok = run_frame([("a", "{'agriculture': False, 'hydrological_resources': False}", None, None),
                        ("b", "{'agriculture': False, 'hydrological_resources': True}", None, None)])
    table, invalid = prediction_table(truth, [("m", "s", run_ok)], outputs, QUALITY, multilabel=True)
    assert table["m-s"].tolist() == [[], ["hydrology"]] and invalid.empty


def test_prediction_table_requires_uwr():
    truth = pd.DataFrame({"file_name": ["a", "z"], "y_true": [1, 0]})
    with pytest.raises(ValueError):
        prediction_table(truth, [], {"drought": "y_pred"}, QUALITY)


def test_check_subset():
    check_subset(pd.Series(["a"]), pd.Series(["a", "b"]))
    with pytest.raises(ValueError):
        check_subset(pd.Series(["c"]), pd.Series(["a", "b"]))


def test_onehot_table():
    table = pd.DataFrame({"file_name": ["a", "b", "c"], "uwr": [0.1, 0.2, 0.3], "empty_text": [False] * 3,
                          "y_true": [["agriculture", "energy"], [], ["energy"]],
                          "m-s": [["agriculture"], None, []]})
    out = onehot_table(table, ["m-s"], ["agriculture", "energy"])
    assert out.columns.tolist() == ["file_name", "uwr", "empty_text", "true_agriculture", "true_energy",
                                    "m-s.agriculture", "m-s.energy"]
    assert out["true_agriculture"].tolist() == [1, 0, 0] and out["true_energy"].tolist() == [1, 0, 1]
    assert out.loc[0, "m-s.agriculture"] == 1 and out.loc[0, "m-s.energy"] == 0
    assert out.loc[1, ["m-s.agriculture", "m-s.energy"]].isna().all()  # invalid output
    assert out.loc[2, ["m-s.agriculture", "m-s.energy"]].tolist() == [0, 0]
    assert str(out["m-s.energy"].dtype) == "Int64"


def test_onehot_table_rejects_unknown_label():
    table = pd.DataFrame({"file_name": ["a"], "y_true": [["fire"]], "m-s": [[]]})
    with pytest.raises(ValueError):
        onehot_table(table, ["m-s"], ["agriculture"])


def test_onehot_table_from_parquet(tmp_path):
    """Label lists read back from Parquet are numpy arrays."""
    table = pd.DataFrame({"file_name": ["a", "b"], "y_true": [["energy"], []], "m-s": [None, ["energy"]]})
    table.to_parquet(tmp_path / "t.parquet")
    out = onehot_table(pd.read_parquet(tmp_path / "t.parquet"), ["m-s"], ["energy"])
    assert out["true_energy"].tolist() == [1, 0]
    assert pd.isna(out.loc[0, "m-s.energy"]) and out.loc[1, "m-s.energy"] == 1
