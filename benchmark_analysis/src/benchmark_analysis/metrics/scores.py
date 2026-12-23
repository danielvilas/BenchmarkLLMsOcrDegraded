"""F1 scores (with precision and recall) and detection confusion matrices per CIENA_LLM run, from the prediction tables of step 5.

Invalid outputs (null cells) count as errors: they are scored as the wrong answer. In detection the
prediction is the opposite of the truth (a false negative on an event page, a false positive otherwise);
in classification every label is the opposite of the truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

RUN_COLUMNS = ["model", "summary_strategy", "run"]


def as_errors(y_true: np.ndarray, y_pred: pd.Series | pd.DataFrame) -> np.ndarray:
    """Predictions as int 0/1, with every null (invalid output) replaced by the opposite of the truth."""
    pred = y_pred.to_numpy(dtype="float64", na_value=np.nan)
    return np.where(np.isnan(pred), 1 - y_true, pred).astype(int)


def detection_scores(table: pd.DataFrame, runs: list[tuple[str, str, str]], truth_col: str = "y_true"
                     ) -> pd.DataFrame:
    """One row per run: model, summary_strategy, run, pages, positives, invalid, precision, recall, f1
    (positive class: the page reports the event).

    table: detection prediction table (truth_col 0/1, one Int64 column per run). runs: (model, summary
    strategy, run column).
    """
    y_true = table[truth_col].to_numpy(dtype=int)
    rows = []
    for model, strategy, run in runs:
        p, r, f, _ = precision_recall_fscore_support(
            y_true, as_errors(y_true, table[run]), average="binary", zero_division=0)
        rows.append({"model": model, "summary_strategy": strategy, "run": run, "pages": len(table),
                     "positives": int(y_true.sum()), "invalid": int(table[run].isna().sum()),
                     "precision": p, "recall": r, "f1": f})
    return pd.DataFrame(rows)


def detection_confusion(table: pd.DataFrame, runs: list[tuple[str, str, str]], truth_col: str = "y_true"
                        ) -> pd.DataFrame:
    """One row per run: model, summary_strategy, run, tp, fn, fp, tn (pages), invalid.

    Same input and same treatment of invalid outputs as detection_scores: they are included in fn (event pages)
    and fp (other pages); `invalid` says how many they are.
    """
    y_true = table[truth_col].to_numpy(dtype=int)
    rows = []
    for model, strategy, run in runs:
        (tn, fp), (fn, tp) = confusion_matrix(y_true, as_errors(y_true, table[run]), labels=[0, 1]).tolist()
        rows.append({"model": model, "summary_strategy": strategy, "run": run,
                     "tp": tp, "fn": fn, "fp": fp, "tn": tn, "invalid": int(table[run].isna().sum())})
    return pd.DataFrame(rows)


def classification_scores(table: pd.DataFrame, runs: list[tuple[str, str, str]], labels: list[str]
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(overall, per_label) scores of the multi-label classification.

    table: one-hot classification table (true_<label> 0/1 and <run>.<label> Int64 0/1). runs: (model, summary
    strategy, run column prefix). labels: label names, in the order to report them.
    overall: one row per run: model, summary_strategy, run, pages, invalid, micro_/macro_ precision, recall, f1
    (macro: unweighted mean over the labels; a label with no true and no predicted pages scores 0).
    per_label: one row per run and label: model, summary_strategy, run, label, support (true pages),
    predicted (predicted pages), precision, recall, f1.
    """
    y_true = table[[f"true_{label}" for label in labels]].to_numpy(dtype=int)
    overall, per_label = [], []
    for model, strategy, run in runs:
        cols = [f"{run}.{label}" for label in labels]
        y_pred = as_errors(y_true, table[cols])
        key = {"model": model, "summary_strategy": strategy, "run": run}
        row = {**key, "pages": len(table), "invalid": int(table[cols].isna().all(axis=1).sum())}
        for avg in ("micro", "macro"):
            p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
            row |= {f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f}
        overall.append(row)
        p, r, f, s = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
        for i, label in enumerate(labels):
            per_label.append({**key, "label": label, "support": int(s[i]), "predicted": int(y_pred[:, i].sum()),
                              "precision": p[i], "recall": r[i], "f1": f[i]})
    return pd.DataFrame(overall), pd.DataFrame(per_label)
