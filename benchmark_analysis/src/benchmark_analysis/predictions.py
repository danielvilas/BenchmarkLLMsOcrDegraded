"""Prediction tables: one row per page, with page quality (UWR), ground truth and one column per CIENA_LLM run.

Built by step 5 from the task datasets, the CIENA_LLM run folders (io.ciena.read_run) and the page quality
table of step 4; read by the metric steps. An invalid output (see parse_output) leaves the page's cell of that
run null, so that the metrics count it as an error; the reasons are kept in a separate table (invalid_outputs).
"""
from __future__ import annotations

import ast

import pandas as pd

from benchmark_analysis.io.ciena import run_folder_name

RUN_COLUMNS = ["model", "summary_strategy"]
QUALITY_COLUMNS = ["uwr", "empty_text"]


def parse_output(raw, keys: list[str]) -> tuple[dict | None, str | None]:
    """(values, None) if raw is a dict literal with exactly `keys`, all boolean; otherwise (None, reason).

    raw is CIENA_LLM's article_extracted_data, e.g. "{'drought': True}". A missing key, an extra key
    (e.g. a label outside the catalogue) or a non-boolean value (CIENA_LLM writes None when it could
    not parse the model's answer) makes the whole output invalid.
    """
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)) or str(raw).strip() == "":
        return None, "no output"
    try:
        data = ast.literal_eval(str(raw))
    except (ValueError, SyntaxError):
        return None, "unparseable output"
    if not isinstance(data, dict):
        return None, "output is not a dict"
    missing, extra = sorted(set(keys) - set(data)), sorted(set(data) - set(keys))
    if missing or extra:
        return None, "; ".join(filter(None, [missing and f"missing keys {missing}",
                                             extra and f"unexpected keys {extra}"]))
    bad = sorted(k for k in keys if not isinstance(data[k], bool))
    if bad:
        return None, f"non-boolean values for {bad}"
    return {k: data[k] for k in keys}, None


def run_predictions(ids: pd.Series, run: pd.DataFrame, outputs: dict[str, str], id_col: str = "file_name"
                    ) -> pd.DataFrame:
    """Predictions of one run for the pages in ids (in that order).

    run: io.ciena.read_run output. outputs: CIENA key -> prediction column (values Int64 0/1).
    Returns id_col, the prediction columns, parse_ok, parse_error and raw_output. A page is invalid
    (parse_ok False, predictions missing) if it is not in the run's summary.csv, CIENA_LLM excluded it or
    recorded a parsing error for it, or its output fails parse_output.
    """
    pages = pd.DataFrame({id_col: ids.to_numpy()}).merge(run, on=id_col, how="left", validate="one_to_one",
                                                         indicator="in_run")
    keys = list(outputs)
    rows = []
    for page in pages.itertuples(index=False):
        values, error = parse_output(page.raw_output, keys)
        if page.in_run == "left_only":
            values, error = None, "page not in the run output"
        elif pd.notna(page.excluded_reason):
            values, error = None, f"excluded by CIENA_LLM: {page.excluded_reason}"
        elif pd.notna(page.ciena_error):
            values, error = None, f"CIENA_LLM parsing error ({str(page.ciena_error)[:300]})"
        rows.append({**{outputs[k]: (int(values[k]) if values else pd.NA) for k in keys},
                     "parse_ok": values is not None, "parse_error": error})
    preds = pd.DataFrame(rows, columns=[*outputs.values(), "parse_ok", "parse_error"])
    preds = preds.astype({c: "Int64" for c in outputs.values()} | {"parse_ok": bool})
    return pd.concat([pages[[id_col]], preds, pages[["raw_output"]]], axis=1)


def detection_truth(task_df: pd.DataFrame, id_col: str, event_col: str) -> pd.DataFrame:
    """id_col and y_true (0/1) from the detection task dataset (event flag True/False)."""
    flag = task_df[event_col].astype(str).str.strip().str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    if flag.isna().any():
        raise ValueError(f"Unexpected values in {event_col}: {sorted(task_df.loc[flag.isna(), event_col].unique())}")
    return pd.DataFrame({id_col: task_df[id_col], "y_true": flag.astype(int)})


def classification_truth(task_df: pd.DataFrame, id_col: str, labels: dict[str, str]) -> pd.DataFrame:
    """id_col and y_true, the list of the page's labels (English names, in the order of `labels`; [] if none),
    from the classification task dataset. labels: dataset column (0/1) -> English label name.
    """
    flags = {}
    for col in labels:
        values = pd.to_numeric(task_df[col], errors="coerce")
        if not values.isin([0, 1]).all():
            raise ValueError(f"Label column {col} has values other than 0/1")
        flags[labels[col]] = values.astype(int).to_numpy()
    y_true = [[name for name in flags if flags[name][i]] for i in range(len(task_df))]
    return pd.DataFrame({id_col: task_df[id_col].to_numpy(), "y_true": y_true})


def prediction_table(truth: pd.DataFrame, runs: list[tuple[str, str, pd.DataFrame]], outputs: dict[str, str],
                     quality: pd.DataFrame, id_col: str = "file_name", multilabel: bool = False
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(table, invalid) for one task.

    table: one row per page of truth: id_col, uwr, empty_text, the truth columns, then one column per run named
    <model>-<summary strategy> (its run folder name), in the order of runs. Detection (multilabel False,
    outputs = {CIENA key: any name}): the prediction as Int64 0/1. Classification (multilabel True, outputs =
    {CIENA key: label name}): the list of predicted label names ([] if none). Null where the output is invalid.

    invalid: one row per invalid output: id_col, model, summary_strategy, parse_error, raw_output.

    runs: (model, summary strategy, io.ciena.read_run output). quality: step 4 page quality table; every page
    of truth must be in it (ValueError otherwise).
    """
    missing = set(truth[id_col]) - set(quality[id_col])
    if missing:
        raise ValueError(f"{len(missing)} pages without UWR, e.g. {sorted(missing)[:3]}")
    table = quality[[id_col, *QUALITY_COLUMNS]].merge(truth, on=id_col, how="right", validate="one_to_one")
    columns, invalid = {}, []
    for model, strategy, run in runs:
        preds = run_predictions(table[id_col], run, outputs, id_col)
        cols = list(outputs.values())
        if multilabel:
            values = [[c for c in cols if row[c] == 1] if ok else None
                      for row, ok in zip(preds[cols].to_dict("records"), preds["parse_ok"])]
            columns[run_folder_name(model, strategy)] = pd.Series(values, dtype=object)
        else:
            columns[run_folder_name(model, strategy)] = preds[cols[0]]
        bad = preds.loc[~preds["parse_ok"], [id_col, "parse_error", "raw_output"]]
        invalid.append(bad.assign(model=model, summary_strategy=strategy))
    table = pd.concat([table, pd.DataFrame(columns, index=table.index)], axis=1)
    invalid_cols = [id_col, *RUN_COLUMNS, "parse_error", "raw_output"]
    invalid = pd.concat(invalid, ignore_index=True)[invalid_cols] if invalid else pd.DataFrame(columns=invalid_cols)
    return table, invalid


def invalid_rates(table: pd.DataFrame, runs: list[tuple[str, str]]) -> pd.DataFrame:
    """Pages, invalid outputs (null cells) and invalid rate per run, from a prediction table.

    runs: (model, summary strategy) of the run columns.
    """
    rows = []
    for model, strategy in runs:
        invalid = int(table[run_folder_name(model, strategy)].isna().sum())
        rows.append({"model": model, "summary_strategy": strategy, "pages": len(table), "invalid": invalid,
                     "invalid_rate": invalid / len(table) if len(table) else float("nan")})
    return pd.DataFrame(rows, columns=[*RUN_COLUMNS, "pages", "invalid", "invalid_rate"])


def check_subset(classification_ids: pd.Series, detection_ids: pd.Series) -> None:
    """Raise ValueError unless every classification page is a detection page."""
    extra = set(classification_ids) - set(detection_ids)
    if extra:
        raise ValueError(f"{len(extra)} classification pages not in detection, e.g. {sorted(extra)[:3]}")


def onehot_table(table: pd.DataFrame, run_columns: list[str], labels: list[str], truth_col: str = "y_true"
                 ) -> pd.DataFrame:
    """One-hot version of a classification prediction table (label lists, see prediction_table).

    Keeps the columns before truth_col (file_name, uwr, empty_text), then true_<label> (int 0/1) for each label,
    then <run>.<label> (Int64 0/1) for each run column and label, in the given orders. An invalid output (null
    run cell) gives null in all its run's label columns. Raises ValueError on a label not in `labels`.
    """
    def flags(values, name: str, nullable: bool) -> dict[str, list]:
        out = {label: [] for label in labels}
        for v in values:
            if v is None or (not hasattr(v, "__len__") and pd.isna(v)):
                if not nullable:
                    raise ValueError(f"Null in {name}")
                for label in labels:
                    out[label].append(pd.NA)
                continue
            unknown = set(v) - set(labels)
            if unknown:
                raise ValueError(f"Labels {sorted(unknown)} in {name} are not in the catalogue {labels}")
            for label in labels:
                out[label].append(int(label in v))
        return out

    keep = list(table.columns[:table.columns.get_loc(truth_col)])
    columns = {f"true_{label}": pd.Series(v, dtype=int, index=table.index)
               for label, v in flags(table[truth_col], truth_col, nullable=False).items()}
    for run in run_columns:
        columns |= {f"{run}.{label}": pd.Series(v, dtype="Int64", index=table.index)
                    for label, v in flags(table[run], run, nullable=True).items()}
    return pd.concat([table[keep], pd.DataFrame(columns, index=table.index)], axis=1)
