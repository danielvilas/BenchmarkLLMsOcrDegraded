import pandas as pd
import pytest

from benchmark_analysis.tables import grid_html, interval_grid, score_grid

MODELS = {"m2": {"label": "Model 2"}, "m1": {"label": "Model <1>"}}
STRATEGIES = {"a": {"label": "A"}, "b": {"label": "B"}}
SCORES = pd.DataFrame({"model": ["m1", "m1", "m2", "m2"], "summary_strategy": ["a", "b", "a", "b"],
                       "f1": [0.5, 0.91234, 0.7, 0.2]})


def test_score_grid():
    grid = score_grid(SCORES, "f1", MODELS, STRATEGIES)
    assert grid.index.tolist() == ["Model 2", "Model <1>"]  # config order, display labels
    assert grid.columns.tolist() == ["A", "B"] and grid.index.name == "Model"
    assert grid.values.tolist() == [[0.7, 0.2], [0.5, 0.91234]]


def test_score_grid_missing_or_repeated_run():
    with pytest.raises(ValueError):
        score_grid(SCORES.iloc[:3], "f1", MODELS, STRATEGIES)
    with pytest.raises(ValueError):
        score_grid(pd.concat([SCORES, SCORES.iloc[:1]]), "f1", MODELS, STRATEGIES)


def test_grid_html():
    page = grid_html(score_grid(SCORES, "f1", MODELS, STRATEGIES), "Table 1. F1 & more")
    assert page.startswith("<!DOCTYPE html>") and "<caption" in page
    assert "Table 1. F1 &amp; more" in page and "Model &lt;1&gt;" in page  # escaped
    assert "<b>0.700</b>" in page and "<b>0.912</b>" in page  # best of each row (model)
    assert ">0.500<" in page and ">0.200<" in page
    assert page.index("Model 2") < page.index("Model &lt;1&gt;")


def test_intervals():
    scores = SCORES.assign(f1_low=SCORES["f1"] - 0.1, f1_high=SCORES["f1"] + 0.05)
    intervals = interval_grid(scores, "f1", MODELS, STRATEGIES)
    assert intervals.loc["Model <1>"].tolist() == ["[0.400, 0.550]", "[0.812, 0.962]"]
    page = grid_html(score_grid(scores, "f1", MODELS, STRATEGIES), "t", intervals=intervals)
    assert "<b>0.912</b>&nbsp;[0.812,&nbsp;0.962]" in page and ">0.200&nbsp;[0.100,&nbsp;0.250]<" in page


def test_grid_html_bold_options():
    scores = SCORES.assign(f1=[0.5, 0.4, 0.7, 0.9])  # rows: Model 2 [0.7, 0.9], Model <1> [0.5, 0.4]
    grid = score_grid(scores, "f1", MODELS, STRATEGIES)
    row = grid_html(grid, "t")
    assert row.count("<b>") == 2 and "<b>0.900</b>" in row and "<b>0.500</b>" in row
    column = grid_html(grid, "t", bold="column")
    assert column.count("<b>") == 2 and "<b>0.700</b>" in column and "<b>0.900</b>" in column
    assert "<b>" not in grid_html(grid, "t", bold=None)
    with pytest.raises(ValueError):
        grid_html(grid, "t", bold="cell")
