"""OCR quality of the pages: Unknown Words Ratio (UWR, library unknown_words_ratio) of the OCR text, and a
report that relates it to the quality of the image layer (see io.pdf_images)."""
from __future__ import annotations

import pandas as pd

UWR_COL = "uwr"
EMPTY_COL = "empty_text"
# unknown_words_ratio.UWR reads the spaCy docs from this column name (hardcoded in the library)
_NLP_COL = "NLP"


def uwr_table(df: pd.DataFrame, scorer, id_col: str = "file_name", text_col: str = "text") -> pd.DataFrame:
    """id_col, uwr and empty_text for each row of df (text in text_col); the text and spaCy columns are dropped.

    scorer: an unknown_words_ratio.UWR instance. Its calc_UWR_df tokenizes the texts itself
    (spacy_tokenize_df), so they are not tokenized beforehand. The library gives UWR 0.0 to a text with
    no words, so empty_text flags blank texts, whose 0.0 does not mean good OCR.
    """
    scored = scorer.calc_UWR_df(df[[id_col, text_col]].copy(), text_col=text_col, nlp_col=_NLP_COL, uwr_col=UWR_COL)
    return pd.DataFrame({
        id_col: scored[id_col].to_numpy(),
        UWR_COL: scored[UWR_COL].astype(float).to_numpy(),
        EMPTY_COL: scored[text_col].str.strip().eq("").to_numpy(),
    })


def uwr_by(df: pd.DataFrame, group: pd.Series | str) -> pd.DataFrame:
    """Pages and UWR summary (mean, median, p25, p75) per group, over the pages with text (empty_text False).

    The pages column counts all pages of the group, the UWR columns only those with text.
    Groups in sorted order; missing group values are shown as "unknown".
    """
    key = (df[group] if isinstance(group, str) else group).astype("object").where(lambda s: s.notna(), "unknown")
    name = group if isinstance(group, str) else (group.name or "group")
    scored = df[UWR_COL].where(~df[EMPTY_COL])
    g = scored.groupby(key.rename(name), sort=True)
    return pd.DataFrame({
        "pages": key.groupby(key.rename(name)).size(),
        "uwr_mean": g.mean(), "uwr_median": g.median(), "uwr_p25": g.quantile(0.25), "uwr_p75": g.quantile(0.75),
    })


_GROUPS = [
    ("publication decade", "publication_decade"), ("image format", "image_format"),
    ("resolution (dpi, rounded to 10)", "dpi_rounded"), ("colour mode", "color_mode"),
    ("colour depth (bits per pixel)", "bits_per_pixel"), ("digitization year", "digitization_year"),
    ("PDF producer", "pdf_producer"),
]


def quality_report(df: pd.DataFrame, id_col: str = "file_name", spacy_model: str = "") -> str:
    """Markdown report on UWR and image quality, from the page quality table (uwr_table joined with
    io.pdf_images.image_layer_table), with a comparison of the papers and then one section per paper.
    Paper (first part of the file name, shown capitalised) and publication decade come from the file name."""
    df = df.assign(
        paper=df[id_col].str.split("_").str[0].str.capitalize(),
        publication_decade=(df[id_col].str.split("_").str[1].astype(int) // 10 * 10).astype(str) + "s",
        dpi_rounded=df["dpi"].round(-1).astype("Int64"),
        digitization_year=df["digitization_year"].astype("Int64"),
    )
    lines = [
        "# Page quality report: OCR text (UWR) and image layer",
        "",
        f"Pages: {len(df)}; with empty OCR text: {int(df[EMPTY_COL].sum())} (left out of every UWR figure).",
        "",
        "- UWR (Unknown Words Ratio): share of the words of the OCR text (without punctuation and stop words) "
        f"that are not in the vocabulary of the spaCy model{f' `{spacy_model}`' if spacy_model else ''}; "
        "higher means worse OCR.",
        "- dpi: effective resolution of the scan (pixels per inch of the printed page size).",
        "- Digitization year: year of the PDF creation date written by the scanning/OCR software; unknown where "
        "the PDF lost it.",
        "",
        "## Papers compared",
        "",
        _markdown(uwr_by(df, "paper")),
        "",
    ]
    for paper, pages in df.groupby("paper", sort=True):
        lines += _paper_section(paper, pages)
    return "\n".join(lines).rstrip("\n")


def _paper_section(paper: str, df: pd.DataFrame) -> list[str]:
    """Report lines for the pages of one paper."""
    text = df.loc[~df[EMPTY_COL], UWR_COL]
    lines = [
        f"## {paper}",
        "",
        f"Pages: {len(df)}; with empty OCR text: {int(df[EMPTY_COL].sum())}.",
        "",
        "### Unknown Words Ratio",
        "",
        _markdown(text.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).rename("uwr").to_frame().T, index=False),
        "",
        "### Image size and resolution",
        "",
        _markdown(df[["width_px", "height_px", "dpi"]].describe().T.drop(columns="count").round(1)
                  .rename_axis("measure")),
        "",
    ]
    for title, col in _GROUPS:
        lines += [f"### UWR by {title}", "", _markdown(uwr_by(df, col)), ""]
    return lines


def _markdown(table: pd.DataFrame, index: bool = True, digits: int = 3) -> str:
    """Plain markdown table (floats rounded to `digits`)."""
    if index:
        table = table.reset_index()
    def cell(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.{digits}f}".rstrip("0").rstrip(".")
        return str(v)
    header = "| " + " | ".join(map(str, table.columns)) + " |"
    sep = "|" + "|".join("---" for _ in table.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, sep, *body])
