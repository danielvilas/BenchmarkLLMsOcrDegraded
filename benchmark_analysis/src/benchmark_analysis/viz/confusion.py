"""Figure with the detection confusion matrix of every run: models in rows, summary strategies in columns."""
from __future__ import annotations

from string import ascii_lowercase

import matplotlib
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from benchmark_analysis.viz.style import BLUES, INK, LINE_PT, MAX_HEIGHT_MM, MM, WIDTH_MM, rc_params, text_color

# Layout in mm
LEFT, RIGHT, TOP, BOTTOM = 22, 0.5, 5, 11.5  # margins: model names and row ticks; column names; column ticks
GAP_X, LETTER_H, PANEL_H = 3, 5, 21.5  # between columns; strip above each matrix for its letter; matrix height


def add_panel_letters(confusion: pd.DataFrame, models: dict, strategies: dict) -> pd.DataFrame:
    """The runs sorted as in the figure (row by row, config order), with a first column `panel`: a, b, c...

    confusion: one row per run (metrics.scores.detection_confusion). models, strategies: config `models` and
    `summary_strategies`. Raises ValueError if a run is missing or repeated, or if there are over 26.
    """
    order = pd.MultiIndex.from_product([list(models), list(strategies)], names=["model", "summary_strategy"])
    indexed = confusion.set_index(["model", "summary_strategy"])
    if len(order) > len(ascii_lowercase):
        raise ValueError(f"{len(order)} panels, but only {len(ascii_lowercase)} letters")
    if indexed.index.has_duplicates or set(indexed.index) != set(order):
        raise ValueError("The confusion matrices must have each model x summary strategy exactly once")
    out = indexed.reindex(order).reset_index()
    out.insert(0, "panel", list(ascii_lowercase[:len(out)]))
    return out


def confusion_figure(panels: pd.DataFrame, models: dict, strategies: dict, classes: tuple[str, str]) -> Figure:
    """Grid of 2x2 matrices (rows: actual class, columns: predicted), each with its letter.

    Cells show the pages and their percentage of the actual class (matrix row), which also sets the shade, on
    the same 0-100% scale in every matrix. panels: output of add_panel_letters. classes: names of the positive
    and negative class; use a line break in long names.
    """
    n_rows, n_cols = len(models), len(strategies)
    height = TOP + n_rows * (LETTER_H + PANEL_H) + BOTTOM
    if height > MAX_HEIGHT_MM:
        raise ValueError(f"The figure would be {height} mm high; the maximum is {MAX_HEIGHT_MM} mm")
    panel_w = (WIDTH_MM - LEFT - RIGHT - (n_cols - 1) * GAP_X) / n_cols

    with matplotlib.rc_context(rc_params()):
        fig = Figure(figsize=(WIDTH_MM * MM, height * MM), facecolor="white")

        def write(x: float, y: float, text: str, **kwargs) -> None:
            """Text at x, y mm from the top left corner."""
            fig.text(x / WIDTH_MM, 1 - y / height, text, **kwargs)

        for i, panel in enumerate(panels.itertuples(index=False)):
            row, col = divmod(i, n_cols)
            x = LEFT + col * (panel_w + GAP_X)
            y = TOP + row * (LETTER_H + PANEL_H) + LETTER_H
            ax = fig.add_axes((x / WIDTH_MM, 1 - (y + PANEL_H) / height, panel_w / WIDTH_MM, PANEL_H / height))
            _draw_matrix(ax, [[panel.tp, panel.fn], [panel.fp, panel.tn]])
            write(x, y - 1, f"({panel.panel})", fontweight="bold", ha="left", va="baseline")

            if row == 0:
                write(x + panel_w / 2, TOP - 1.2, strategies[panel.summary_strategy]["label"],
                      fontweight="bold", ha="center", va="baseline")
            if row == n_rows - 1:
                ax.set_xticks([0.5, 1.5], classes)
                write(x + panel_w / 2, height - 0.8, "Predicted", ha="center", va="baseline")
            if col == 0:
                ax.set_yticks([0.5, 1.5], classes)
                write(2, y + PANEL_H / 2, models[panel.model]["label"], fontweight="bold",
                      rotation=90, ha="center", va="center")
                write(6.5, y + PANEL_H / 2, "Actual", rotation=90, ha="center", va="center")
    return fig


def _draw_matrix(ax, counts: list[list[int]]) -> None:
    ax.set(xlim=(0, 2), ylim=(2, 0), xticks=[], yticks=[])
    ax.tick_params(length=0, pad=2)
    for r, values in enumerate(counts):
        total = sum(values)
        for c, value in enumerate(values):
            share = value / total if total else 0.0
            color = BLUES(share)
            # Vector rectangles: imshow would put a bitmap in the EPS and PDF
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color, edgecolor=INK, linewidth=LINE_PT))
            ax.text(c + 0.5, r + 0.5, f"{value}\n({share:.1%})", color=text_color(color),
                    ha="center", va="center", linespacing=1.15)


def confusion_caption(panels: pd.DataFrame, models: dict, strategies: dict, task: str, positives: str,
                      negatives: str) -> str:
    """Figure caption that identifies every matrix by its letter and explains the cells.

    task: what is predicted. positives, negatives: names of the pages of each class, in the plural.
    """
    def span(letters: list[str]) -> str:
        return f"{letters[0]}–{letters[-1]}" if len(letters) > 2 else ", ".join(letters)

    first = panels.iloc[0]
    rows = "; ".join(f"({span(g['panel'].tolist())}) {models[m]['label']}"
                     for m, g in panels.groupby("model", sort=False))
    cols = "; ".join(f"({', '.join(g['panel'])}) {strategies[s]['label']}"
                     for s, g in panels.groupby("summary_strategy", sort=False))
    text = (f"Confusion matrices of {task} for each model (rows) and summary strategy (columns). "
            f"Models: {rows}. Summary strategies: {cols}. "
            f"Each cell gives the number of pages and, in parentheses, the percentage of the pages of that actual "
            f"class ({first.tp + first.fn} {positives} and {first.fp + first.tn} {negatives}); darker cells have "
            f"higher percentages.")
    invalid = panels[panels["invalid"] > 0]
    if len(invalid):
        listed = ", ".join(f"{p.invalid} in ({p.panel})" for p in invalid.itertuples())
        text += f" Invalid model outputs are counted as errors: {listed}."
    return text
