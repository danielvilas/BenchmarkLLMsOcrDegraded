import pandas as pd
import pytest

from benchmark_analysis.viz.confusion import add_panel_letters, confusion_caption, confusion_figure
from benchmark_analysis.viz.style import INK, WIDTH_MM, save_figure, text_color

MODELS = {"m1": {"label": "Model 1"}, "m2": {"label": "Model 2"}}
STRATEGIES = {"a": {"label": "none"}, "b": {"label": "short"}, "c": {"label": "expert"}}


@pytest.fixture
def confusion():
    rows = [{"model": m, "summary_strategy": s, "run": f"{m}-{s}", "tp": 3, "fn": 1, "fp": 2, "tn": 4,
             "invalid": int(m == "m2" and s == "b")} for m in MODELS for s in STRATEGIES]
    return pd.DataFrame(rows[::-1])  # not in config order


def test_add_panel_letters(confusion):
    panels = add_panel_letters(confusion, MODELS, STRATEGIES)
    assert panels["panel"].tolist() == list("abcdef")
    assert panels["run"].tolist() == ["m1-a", "m1-b", "m1-c", "m2-a", "m2-b", "m2-c"]
    with pytest.raises(ValueError, match="exactly once"):
        add_panel_letters(confusion.iloc[1:], MODELS, STRATEGIES)


def test_confusion_figure(confusion):
    fig = confusion_figure(add_panel_letters(confusion, MODELS, STRATEGIES), MODELS, STRATEGIES, ("Yes", "No"))
    assert len(fig.axes) == 6
    assert fig.get_size_inches()[0] * 25.4 == pytest.approx(WIDTH_MM)
    # Rows: actual, columns: predicted, positive class first; percentages by row
    assert [t.get_text() for t in fig.axes[0].texts] == ["3\n(75.0%)", "1\n(25.0%)", "2\n(33.3%)", "4\n(66.7%)"]
    assert {f"({x})" for x in "abcdef"} <= {t.get_text() for t in fig.texts}


def test_save_figure(confusion, tmp_path):
    fig = confusion_figure(add_panel_letters(confusion, MODELS, STRATEGIES), MODELS, STRATEGIES, ("Yes", "No"))
    paths = save_figure(fig, tmp_path, "fig", dpi=50)
    assert [p.name for p in paths] == ["fig.eps", "fig.pdf", "fig.png"] and all(p.stat().st_size for p in paths)
    assert b"/Type3" not in paths[1].read_bytes()  # fonts embedded as TrueType


def test_confusion_caption(confusion):
    text = confusion_caption(add_panel_letters(confusion, MODELS, STRATEGIES), MODELS, STRATEGIES,
                             "x detection", "x pages", "other pages")
    assert "(a–c) Model 1; (d–f) Model 2" in text and "(b, e) short" in text
    assert "4 x pages and 6 other pages" in text and "errors: 1 in (e)." in text


def test_text_color():
    assert text_color("#ffffff") == INK and text_color("#0e3d7e") == "white"
