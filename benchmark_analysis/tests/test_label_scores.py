import pandas as pd
import pytest

from benchmark_analysis.viz.label_scores import label_f1_caption, label_f1_figure

MODELS = {"m1": {"label": "Model1"}, "m2": {"label": "Model2"}}
STRATEGIES = {"a": {"label": "none"}, "b": {"label": "short"}}
LABELS = ["w", "x", "y", "z"]


@pytest.fixture
def per_label():
    rows = [{"model": m, "summary_strategy": s, "label": label, "support": 10 + k, "f1": 0.1 * k + 0.01 * j}
            for k, label in enumerate(LABELS) for j, (m, s) in enumerate((m, s) for m in MODELS for s in STRATEGIES)]
    return pd.DataFrame(rows[::-1])  # not in config order


def test_label_f1_figure(per_label):
    fig = label_f1_figure(per_label, LABELS, MODELS, STRATEGIES)
    assert len(fig.axes) == 4
    names = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert names == ["Model1-none", "Model1-short", "Model2-none", "Model2-short"]
    assert [bar.get_width() for bar in fig.axes[2].patches] == pytest.approx([0.2, 0.21, 0.22, 0.23])
    assert [t.get_text() for t in fig.texts] == ["(a) W", "(b) X", "(c) Y", "(d) Z"]


def test_label_f1_figure_colors(per_label):
    fig = label_f1_figure(per_label, LABELS, MODELS, STRATEGIES)
    colors = [[bar.get_facecolor() for bar in ax.patches] for ax in fig.axes]
    assert len(set(colors[0])) == 4  # one colour per run...
    assert all(c == colors[0] for c in colors)  # ...the same in every panel


def test_label_f1_figure_missing_run(per_label):
    with pytest.raises(ValueError, match="one score per"):
        label_f1_figure(per_label.iloc[1:], LABELS, MODELS, STRATEGIES)


def test_label_f1_caption(per_label):
    assert "(a) w (10 pages); (b) x (11 pages)" in label_f1_caption(per_label, LABELS)
