"""Paper tables: one score per run as a models x summary strategies grid, written as CSV and as HTML
that pastes into Word as a real table."""
from __future__ import annotations

import html

import pandas as pd


def score_grid(scores: pd.DataFrame, value: str, models: dict, strategies: dict) -> pd.DataFrame:
    """Models (rows) x summary strategies (columns) table of one score column.

    scores: one row per run with model and summary_strategy (config keys) and `value`. models, strategies:
    config `models` and `summary_strategies`; their order and `label` fields give the rows, columns and names.
    Raises ValueError if a run is missing or repeated.
    """
    if scores.duplicated(["model", "summary_strategy"]).any():
        raise ValueError("Repeated model x summary strategy in the scores")
    grid = (scores.pivot(index="model", columns="summary_strategy", values=value)
            .reindex(index=list(models), columns=list(strategies)))
    if grid.isna().any().any():
        missing = [f"{m}-{s}" for m in grid.index for s in grid.columns if pd.isna(grid.loc[m, s])]
        raise ValueError(f"No {value} for runs {missing}")
    grid.index = [models[m]["label"] for m in grid.index]
    grid.columns = [strategies[s]["label"] for s in grid.columns]
    return grid.rename_axis(index="Model", columns=None)


def interval_grid(scores: pd.DataFrame, value: str, models: dict, strategies: dict, digits: int = 3) -> pd.DataFrame:
    """Same table as score_grid, with the confidence intervals as text: "[low, high]", with `digits` decimals.
    scores must also have the columns <value>_low and <value>_high (metrics.bootstrap.add_intervals)."""
    low, high = (score_grid(scores, f"{value}_{end}", models, strategies).map(f"{{:.{digits}f}}".format)
                 for end in ("low", "high"))
    return "[" + low + ", " + high + "]"


def difference_grid(differences: pd.DataFrame, models: dict, strategies: dict, baseline: str,
                    digits: int = 3) -> pd.DataFrame:
    """Models x summary strategies table, as text: the score of the baseline strategy, and for the others the
    difference from it with its confidence interval, "+0.116 [+0.094, +0.137]".

    differences: rows of one score of metrics.bootstrap.baseline_differences. Order and names as in score_grid.
    Raises ValueError if a difference is missing or repeated.
    """
    others = {s: info for s, info in strategies.items() if s != baseline}
    value, low, high = (score_grid(differences, col, models, others).map(f"{{:+.{digits}f}}".format)
                        for col in ("difference", "difference_low", "difference_high"))
    grid = value + " [" + low + ", " + high + "]"
    base = differences.drop_duplicates("model").set_index("model")["baseline_score"]
    grid[strategies[baseline]["label"]] = [f"{base[m]:.{digits}f}" for m in models]
    return grid[[info["label"] for info in strategies.values()]]


def grid_html(grid: pd.DataFrame, caption: str, digits: int = 3, bold: str | None = "row",
              intervals: pd.DataFrame | None = None) -> str:
    """Standalone HTML page with the grid as a table: caption, header row, row names in the first column,
    values with `digits` decimals. bold: "row" puts the highest value of each row in bold (the best summary
    strategy of each model), "column" the highest of each column, None nothing; ties (after rounding) are all bold.
    intervals: output of interval_grid, written after each value (never in bold).
    A grid of text (difference_grid) is written as it is, with minus signs for hyphens; it needs bold=None.
    Styles are inline so that the table keeps its borders when pasted into Word."""
    cell = "border:1px solid #000;padding:2px 8px;"
    if bold not in ("row", "column", None):
        raise ValueError(f"bold must be 'row', 'column' or None, not {bold!r}")
    best = grid.max(axis=1 if bold == "row" else 0) if bold else None
    head = "".join(f'<th style="{cell}text-align:center">{html.escape(str(c))}</th>'
                   for c in [grid.index.name or "", *grid.columns])
    rows = []
    for name, values in grid.iterrows():
        cells = [f'<td style="{cell}text-align:left">{html.escape(str(name))}</td>']
        for col, v in values.items():
            if isinstance(v, str):
                text = html.escape(v).replace("-", "\N{MINUS SIGN}").replace(" ", "&nbsp;")
            else:
                text = f"{v:.{digits}f}"
            if bold and round(v, digits) == round(best[name if bold == "row" else col], digits):
                text = f"<b>{text}</b>"
            if intervals is not None:  # non-breaking spaces: keep each cell in one line
                text += "&nbsp;" + html.escape(intervals.loc[name, col]).replace(" ", "&nbsp;")
            cells.append(f'<td style="{cell}text-align:right">{text}</td>')
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8">'
        f"<title>{html.escape(caption)}</title></head>\n<body>\n"
        '<table style="border-collapse:collapse;font-family:\'Times New Roman\',serif;font-size:11pt">\n'
        f'<caption style="caption-side:top;text-align:left;padding-bottom:4px">{html.escape(caption)}</caption>\n'
        f"<thead><tr>{head}</tr></thead>\n<tbody>\n" + "\n".join(rows) + "\n</tbody>\n</table>\n</body></html>\n"
    )
