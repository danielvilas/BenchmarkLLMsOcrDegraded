"""Figure with the change in a score of each summary strategy with respect to the baseline strategy, per model."""
from __future__ import annotations

from string import ascii_lowercase

import matplotlib
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from benchmark_analysis.viz.label_scores import LEGEND_SHADES, MODEL_SHADES
from benchmark_analysis.viz.style import INK, LINE_PT, MM, WIDTH_MM, rc_params

# Layout in mm
LEFT, RIGHT, TOP, BOTTOM = 43, 2, 6, 15  # margins: model names and baseline scores; none; heading; axis and legend
GAP_Y = 13  # between panels (ticks and next heading)
BAR_PITCH, MODEL_GAP = 4.2, 0.5  # height per bar; extra space between models, in bars
LABEL_ROOM = 12  # room for the value written after a bar
MINUS = "\N{MINUS SIGN}"


def strategy_difference_figure(differences: pd.DataFrame, scores: dict[str, str], models: dict, strategies: dict,
                               baseline: str) -> Figure:
    """One panel per score, stacked; per model, one horizontal bar per strategy other than the baseline (0 line).

    differences: output of metrics.bootstrap.baseline_differences. scores: score name -> name to show, as the
    panel heading or, with only one score, in the axis label. models, strategies: config `models` and `summary_strategies`.
    Error bars: confidence intervals. The column before the bars has the score of the baseline. Colours: as in the F1 per label figure (hue: model, shade:
    strategy). All panels share the axis. Raises ValueError if a bar is missing or repeated.
    """
    if len(models) > len(MODEL_SHADES) or len(strategies) > len(LEGEND_SHADES):
        raise ValueError(f"There are colours for {len(MODEL_SHADES)} models and {len(LEGEND_SHADES)} strategies only")
    shown = [(j, s) for j, s in enumerate(strategies) if s != baseline]
    bars = [(m, s) for m in models for _, s in shown]
    colors = [MODEL_SHADES[i][j] for i in range(len(models)) for j, _ in shown]
    n = len(shown)
    y = [i + (i // n) * MODEL_GAP for i in range(len(bars))]
    centers = [sum(y[i:i + n]) / n for i in range(0, len(y), n)]

    panel_h, panel_w = (y[-1] + 1.2) * BAR_PITCH, WIDTH_MM - LEFT - RIGHT
    height = TOP + len(scores) * panel_h + (len(scores) - 1) * GAP_Y + BOTTOM

    data = differences[differences["score"].isin(list(scores))]
    low, high = min(data["difference_low"].min(), 0), max(data["difference_high"].max(), 0)
    # Values are written on the side of the bar's sign: leave room there
    room_low = LABEL_ROOM if (data["difference"] < 0).any() else 1
    room_high = LABEL_ROOM if (data["difference"] >= 0).any() else 1
    per_mm = (high - low) / (panel_w - room_low - room_high)
    xlim = (low - room_low * per_mm, high + room_high * per_mm)

    with matplotlib.rc_context(rc_params()):
        fig = Figure(figsize=(WIDTH_MM * MM, height * MM), facecolor="white")
        for i, (score, heading) in enumerate(scores.items()):
            table = data[data["score"] == score].set_index(["model", "summary_strategy"])
            if table.index.has_duplicates or set(table.index) != set(bars):
                raise ValueError(f"{score}: there must be one difference per model and strategy other than {baseline}")
            table = table.reindex(pd.MultiIndex.from_tuples(bars))
            diff = table["difference"]

            y_mm = TOP + i * (panel_h + GAP_Y)
            ax = fig.add_axes((LEFT / WIDTH_MM, 1 - (y_mm + panel_h) / height, panel_w / WIDTH_MM, panel_h / height))
            ax.barh(y, diff, height=0.8, color=colors)
            errors = [diff - table["difference_low"], table["difference_high"] - diff]
            # White line under the dark one, so that it is visible on the dark bars too
            for color, width in (("white", 2.2), (INK, 0.8)):
                ax.errorbar(diff, y, xerr=errors, fmt="none", ecolor=color, elinewidth=width, capthick=width,
                            capsize=1.6)
            ax.axvline(0, color=INK, linewidth=2 * LINE_PT)
            for pos, row in zip(y, table.itertuples()):
                negative = row.difference < 0
                # The end of the interval on the bar's side is never on the other side of 0
                end = row.difference_low - per_mm if negative else row.difference_high + per_mm
                text = f"{row.difference:+.3f}".replace("-", MINUS)
                ax.text(end, pos, text, ha="right" if negative else "left", va="center_baseline")
            ax.set(xlim=xlim, ylim=(y[-1] + 0.6, -0.6))
            ax.xaxis.set_major_formatter(
                lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.1f}".replace("-", MINUS))
            ax.xaxis.set_major_locator(MultipleLocator(0.1))
            ax.set_yticks([])
            ax.tick_params(axis="x", length=2, width=LINE_PT, pad=2)
            ax.spines[["top", "right", "left"]].set_visible(False)

            def fig_y(pos: float) -> float:
                return 1 - (y_mm + (pos + 0.6) * BAR_PITCH) / height

            for m, center in zip(models, centers):
                fig.text(25 / WIDTH_MM, fig_y(center), models[m]["label"], ha="right", va="center_baseline")
                fig.text((LEFT - 3) / WIDTH_MM, fig_y(center), f"{table.loc[m, 'baseline_score'].iloc[0]:.3f}",
                         ha="right", va="center_baseline")
            head_y = 1 - (y_mm - 1.8) / height
            fig.text((LEFT - 3) / WIDTH_MM, head_y, strategies[baseline]["label"], ha="right", va="baseline")
            if len(scores) > 1:
                fig.text(1 / WIDTH_MM, head_y, f"({ascii_lowercase[i]}) {heading}", fontweight="bold", ha="left",
                         va="baseline")
            if i == len(scores) - 1:
                name = heading if len(scores) == 1 else "F1 score"
                ax.set_xlabel(f"Difference in {name} from {strategies[baseline]['label']}", labelpad=2)
        fig.legend(handles=[Patch(color=LEGEND_SHADES[j], label=strategies[s]["label"]) for j, s in shown],
                   loc="lower center", bbox_to_anchor=((LEFT + panel_w / 2) / WIDTH_MM, 0), ncols=n, frameon=False,
                   labelcolor=INK, borderaxespad=0.2, handlelength=1.2, columnspacing=2)
    return fig


def strategy_difference_caption(scores: dict[str, str], strategies: dict, baseline: str, task: str,
                                level: float) -> str:
    """Figure caption: what the bars and the column are. task: e.g. "drought detection"."""
    base = strategies[baseline]["label"]
    others = " or ".join(info["label"] for s, info in strategies.items() if s != baseline)
    name = next(iter(scores.values())) if len(scores) == 1 else "F1 score"
    panels = "" if len(scores) == 1 else \
        ": " + "; ".join(f"({ascii_lowercase[i]}) {heading}" for i, heading in enumerate(scores.values()))
    return (f"Change in the {name} of {task} when the text is summarized first{panels}. Bars: score with "
            f"{others} minus the score with {base} (the 0 line), for the same model; positive values mean that the summary improves the "
            f"score. The colour shows the model and the shade the summary strategy. The column on the left is the "
            f"{name} of each model with {base}. Error bars: {level:.0%} paired bootstrap confidence intervals of "
            f"the difference. Invalid model outputs are counted as errors.")
