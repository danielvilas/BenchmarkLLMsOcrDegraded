"""Figure style for the paper (Springer artwork rules): sans serif lettering of 8 pt or more at final size,
lines of 0.5 pt or more, fonts embedded, one sequential hue that stays readable in greyscale."""
from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure

MM = 1 / 25.4  # inches
WIDTH_MM = 119  # text width of a small-format, single-column Springer journal
MAX_HEIGHT_MM = 195
FONT_PT = 8
LINE_PT = 0.5
INK = "#1a1a1a"
FONTS = ["Arial", "Helvetica", "Liberation Sans"]  # Liberation Sans has the same metrics as Arial

BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def rc_params() -> dict:
    """Matplotlib settings, for `matplotlib.rc_context`. Uses the first of FONTS that is installed."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in FONTS if f in installed), "DejaVu Sans")
    return {"font.family": family, "font.size": FONT_PT, "text.color": INK, "axes.labelcolor": INK,
            "xtick.color": INK, "ytick.color": INK, "axes.linewidth": LINE_PT,
            "pdf.fonttype": 42, "ps.fonttype": 42}  # 42: embed as TrueType, not Type 3


def save_figure(fig: Figure, folder: Path, name: str, formats: tuple[str, ...] = ("eps", "pdf", "png"),
                dpi: int = 600) -> list[Path]:
    """Save the figure as <folder>/<name>.<format> at its exact size; returns the paths. dpi: for bitmaps.
    The style must be active here too: the font embedding settings apply when saving."""
    paths = [folder / f"{name}.{ext}" for ext in formats]
    with matplotlib.rc_context(rc_params()):
        for path in paths:
            fig.savefig(path, dpi=dpi)
    return paths


def text_color(background) -> str:
    """INK or white, whichever has the higher contrast (WCAG) on the background colour."""
    def luminance(color) -> float:
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    bg = luminance(background)
    return "white" if 1.05 / (bg + 0.05) > (bg + 0.05) / (luminance(INK) + 0.05) else INK
