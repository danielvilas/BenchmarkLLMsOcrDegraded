import pandas as pd
import pytest

from benchmark_analysis.metrics.bootstrap import baseline_differences
from benchmark_analysis.viz.strategy_differences import strategy_difference_caption, strategy_difference_figure

MODELS = {"m1": {"label": "Model1"}, "m2": {"label": "Model2"}}
STRATEGIES = {"no": {"label": "none"}, "a": {"label": "short"}, "b": {"label": "long"}}
RUNS = [(m, s, f"{m}-{s}") for m in MODELS for s in STRATEGIES]
SCORES = {"x": "Score X", "y": "Score Y"}


def pair(score, a, b, score_a, score_b, significant=False):
    d = score_a - score_b
    return {"score": score, "run_a": a, "run_b": b, "score_a": score_a, "score_b": score_b, "difference": d,
            "difference_low": d - 0.01, "difference_high": d + 0.03, "p_value": 0.01, "p_holm": 0.02,
            "significant": significant}


@pytest.fixture
def pairs():
    return pd.DataFrame([row for score in SCORES for row in (
        pair(score, "m1-no", "m1-a", 0.5, 0.7, True),
        pair(score, "m1-b", "m1-no", 0.4, 0.5),  # baseline second
        pair(score, "m1-a", "m1-b", 0.7, 0.4),  # not with the baseline
        pair(score, "m2-no", "m2-a", 0.6, 0.6),
        pair(score, "m2-no", "m2-b", 0.6, 0.3),
        pair(score, "m1-no", "m2-no", 0.5, 0.6))])


def test_baseline_differences(pairs):
    out = baseline_differences(pairs, RUNS, "no")
    x = out[out["score"] == "x"]
    assert list(zip(x["model"], x["summary_strategy"])) == [("m1", "a"), ("m1", "b"), ("m2", "a"), ("m2", "b")]
    assert x["difference"].tolist() == pytest.approx([0.2, -0.1, 0, -0.3])
    assert x["baseline_score"].tolist() == [0.5, 0.5, 0.6, 0.6]
    assert x["strategy_score"].tolist() == [0.7, 0.4, 0.6, 0.3]
    # The interval changes sign with the difference only when the pair is stored as baseline - strategy
    assert x["difference_low"].tolist() == pytest.approx([0.17, -0.11, -0.03, -0.33])
    assert x["difference_high"].tolist() == pytest.approx([0.21, -0.07, 0.01, -0.29])
    assert x["significant"].tolist() == [True, False, False, False]


def test_baseline_differences_missing_pair(pairs):
    with pytest.raises(ValueError, match="0 rows compare m1-a"):
        baseline_differences(pairs.iloc[1:], RUNS, "no")


def test_figure(pairs):
    table = baseline_differences(pairs, RUNS, "no")
    fig = strategy_difference_figure(table.iloc[::-1], SCORES, MODELS, STRATEGIES, "no")
    assert len(fig.axes) == 2
    assert [b.get_width() for b in fig.axes[0].patches] == pytest.approx([0.2, -0.1, 0, -0.3])
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert texts[0] == "+0.200" and texts[1] == "\N{MINUS SIGN}0.100"
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()
    assert {"(a) Score X", "(b) Score Y", "Model1", "0.500"} <= {t.get_text() for t in fig.texts}
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["short", "long"]


def test_figure_missing_bar(pairs):
    table = baseline_differences(pairs, RUNS, "no")
    with pytest.raises(ValueError, match="one difference per model"):
        strategy_difference_figure(table.iloc[1:], SCORES, MODELS, STRATEGIES, "no")


def test_caption():
    text = strategy_difference_caption(SCORES, STRATEGIES, "no", "some task", 0.95)
    assert "(a) Score X; (b) Score Y" in text and "short or long minus the score with none" in text
    single = strategy_difference_caption({"x": "X"}, STRATEGIES, "no", "some task", 0.95)
    assert "(a)" not in single and "Change in the X of some task" in single
