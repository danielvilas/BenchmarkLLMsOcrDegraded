"""Figure with the F1 score of every run for each label of the classification task: one bar chart per label."""
from __future__ import annotations

from string import ascii_lowercase

import matplotlib
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from benchmark_analysis.viz.style import INK, LINE_PT, MAX_HEIGHT_MM, MM, WIDTH_MM, rc_params

# Layout in mm
LEFT, RIGHT, TOP, BOTTOM = 44, 2, 5, 15  # margins: bar names; none; panel heading; axis label and legend
GAP_X, GAP_Y = 5, 11  # between columns; between rows (ticks and next heading)
BAR_PITCH, MODEL_GAP = 3.7, 0.35  # height per bar; extra space between models, in bars
N_COLS = 2
# One hue per model (config order), one shade per summary strategy: light, medium, dark. Each step has the same
# lightness in every hue, so the strategies stay distinct in greyscale; the order keeps neighbouring models apart
# for colour-blind readers.
MODEL_SHADES = [
    ["#82b6f8", "#2a80e2", "#0e4786"],  # blue
    ["#7ec78d", "#059a46", "#005725"],  # green
    ["#bda3ee", "#9163d5", "#53347e"],  # violet
    ["#ceb05b", "#9c7c03", "#584503"],  # ochre
    ["#e895bc", "#c74c8e", "#742651"],  # magenta
    ["#ed9c77", "#cf5604", "#772e00"],  # orange
]
LEGEND_SHADES = ["#b4b4b4", "#808080", "#484848"]  # the same three steps in grey, for the legend


def label_f1_figure(per_label: pd.DataFrame, labels: list[str], models: dict, strategies: dict) -> Figure:
    """Two-column grid with a panel per label; one horizontal bar per run, named <model>-<strategy>.

    All panels share the 0-1 axis and the order of the bars (config order, grouped by model), so the names are
    written once per row of panels. per_label: output of metrics.scores.classification_scores (second table).
    models, strategies: config `models` and `summary_strategies`; their `label` gives the names.
    Raises ValueError if a run is missing or repeated for a label.
    """
    if len(models) > len(MODEL_SHADES) or len(strategies) > len(LEGEND_SHADES):
        raise ValueError(f"There are colours for {len(MODEL_SHADES)} models and {len(LEGEND_SHADES)} strategies only")
    runs = [(m, s) for m in models for s in strategies]
    names = [f"{models[m]['label']}-{strategies[s]['label']}" for m, s in runs]
    colors = [MODEL_SHADES[i][j] for i in range(len(models)) for j in range(len(strategies))]
    y = [i + (i // len(strategies)) * MODEL_GAP for i in range(len(runs))]

    n_rows = -(-len(labels) // N_COLS)
    panel_h = (y[-1] + 1.2) * BAR_PITCH
    panel_w = (WIDTH_MM - LEFT - RIGHT - (N_COLS - 1) * GAP_X) / N_COLS
    height = TOP + n_rows * panel_h + (n_rows - 1) * GAP_Y + BOTTOM
    if height > MAX_HEIGHT_MM:
        raise ValueError(f"The figure would be {height:.0f} mm high; the maximum is {MAX_HEIGHT_MM} mm")

    with matplotlib.rc_context(rc_params()):
        fig = Figure(figsize=(WIDTH_MM * MM, height * MM), facecolor="white")
        for i, label in enumerate(labels):
            scores = per_label[per_label["label"] == label].set_index(["model", "summary_strategy"])
            if scores.index.has_duplicates or set(scores.index) != set(runs):
                raise ValueError(f"{label}: there must be one score per model x summary strategy")
            f1 = scores["f1"].reindex(pd.MultiIndex.from_tuples(runs)).tolist()

            row, col = divmod(i, N_COLS)
            x_mm, y_mm = LEFT + col * (panel_w + GAP_X), TOP + row * (panel_h + GAP_Y)
            ax = fig.add_axes((x_mm / WIDTH_MM, 1 - (y_mm + panel_h) / height, panel_w / WIDTH_MM, panel_h / height))
            ax.barh(y, f1, height=0.8, color=colors)
            for pos, value in zip(y, f1):
                ax.text(value + 0.02, pos, f"{value:.3f}", ha="left", va="center_baseline")
            ax.set(xlim=(0, 1), ylim=(y[-1] + 0.6, -0.6), xticks=[0, 0.5, 1])
            ax.set_xticklabels(["0", "0.5", "1"])
            ax.set_yticks(y, names if col == 0 else [""] * len(y))
            ax.tick_params(axis="y", length=0, pad=2)
            ax.tick_params(axis="x", length=2, width=LINE_PT, pad=2)
            ax.spines[["top", "right"]].set_visible(False)
            if row == n_rows - 1:
                ax.set_xlabel("F1 score", labelpad=2)
            fig.text(x_mm / WIDTH_MM, 1 - (y_mm - 1.2) / height, f"({ascii_lowercase[i]}) {label.capitalize()}",
                     fontweight="bold", ha="left", va="baseline")
        fig.legend(handles=[Patch(color=c, label=info["label"]) for c, info in zip(LEGEND_SHADES, strategies.values())],
                   loc="lower center", bbox_to_anchor=(0.5, 0), ncols=len(strategies), frameon=False,
                   labelcolor=INK, borderaxespad=0.2, handlelength=1.2, columnspacing=2)
    return fig


def label_f1_caption(per_label: pd.DataFrame, labels: list[str]) -> str:
    """Figure caption: what is plotted, the number of pages of each label and how invalid outputs count."""
    support = per_label.groupby("label")["support"].first()
    panels = "; ".join(f"({ascii_lowercase[i]}) {label} ({support[label]} pages)" for i, label in enumerate(labels))
    return (f"F1 score of drought impact classification for each impact type: {panels}. Each bar is one model and "
            f"summary strategy, named model-strategy; the colour shows the model and the shade (light, medium, dark) the "
            f"summary strategy. A page may have several "
            f"impact types or none. Invalid model outputs are counted as errors.")
