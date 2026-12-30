"""Paired cluster bootstrap of the F1 scores: confidence intervals, and differences between runs.

- Cluster: pages of the same issue are not independent, so whole issues are drawn with replacement, not pages
  (Field & Welsh 2007).
- Paired: every run is scored on the same resamples, so two runs can be compared resample by resample
  (Berg-Kirkpatrick et al. 2012).
Resamples are held as counts (how many times each issue is drawn). Scores are computed from the TP, FP and FN of
each issue, which gives the same result as scoring the resampled pages.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from benchmark_analysis.metrics.scores import as_errors

SCORES = ["precision", "recall", "f1"]


@dataclass(frozen=True)
class Resamples:
    codes: np.ndarray  # issue number of each page
    draws: np.ndarray  # resamples x issues: times that each issue is drawn

    @property
    def n_issues(self) -> int:
        return self.draws.shape[1]


def issue_ids(file_names: pd.Series) -> pd.Series:
    """Newspaper and issue date of each page: the file name up to `_page_`. All the pages of a monthly PDF
    (day 00) share one ID. Raises ValueError if a file name has no `_page_`."""
    ids = file_names.str.extract(r"^(.+)_page_\d+", expand=False)
    if ids.isna().any():
        raise ValueError(f"File names without an issue, e.g. {file_names[ids.isna()].head(3).tolist()}")
    return ids


def draw_resamples(issues: pd.Series, n_resamples: int, seed: int) -> Resamples:
    """Draw n_resamples samples of the issues, each with as many issues as the data, with replacement."""
    codes, names = pd.factorize(issues)
    n = len(names)
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_resamples)
    return Resamples(codes, draws.astype("float32"))  # float: fast matrix product; exact for these counts


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, 0 where den is 0 (as zero_division=0 in scikit-learn)."""
    return np.divide(num, den, out=np.zeros(np.shape(num), dtype=float), where=den > 0)


def _resampled_counts(y_true: np.ndarray, y_pred: np.ndarray, resamples: Resamples) -> list[np.ndarray]:
    """TP, FP and FN of every resample (rows) and label (columns). y_true, y_pred: pages x labels, 0/1."""
    counts = []
    for hits in (y_true & y_pred, (1 - y_true) & y_pred, y_true & (1 - y_pred)):
        per_issue = np.zeros((resamples.n_issues, y_true.shape[1]), dtype="float32")
        np.add.at(per_issue, resamples.codes, hits)
        counts.append((resamples.draws @ per_issue).astype(float))
    return counts


def _prf(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> dict[str, np.ndarray]:
    return {"precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn)}


def bootstrap_detection(table: pd.DataFrame, runs: list[tuple[str, str, str]], resamples: Resamples,
                        truth_col: str = "y_true") -> dict[str, pd.DataFrame]:
    """Score name (precision, recall, f1) -> resamples x runs table. Same input as scores.detection_scores."""
    y_true = table[truth_col].to_numpy(dtype=int)
    out = {score: {} for score in SCORES}
    for _, _, run in runs:
        counts = _resampled_counts(y_true[:, None], as_errors(y_true, table[run])[:, None], resamples)
        for score, values in _prf(*counts).items():
            out[score][run] = values[:, 0]
    return {score: pd.DataFrame(by_run) for score, by_run in out.items()}


def bootstrap_classification(table: pd.DataFrame, runs: list[tuple[str, str, str]], labels: list[str],
                             resamples: Resamples) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """(overall, per_label), as scores.classification_scores, whose input is the same.

    overall: score name (micro_f1, macro_f1, micro_precision...) -> resamples x runs table.
    per_label: score name (precision, recall, f1) -> resamples x (run, label) table.
    """
    y_true = table[[f"true_{label}" for label in labels]].to_numpy(dtype=int)
    overall = {f"{avg}_{score}": {} for avg in ("micro", "macro") for score in SCORES}
    per_label = {score: {} for score in SCORES}
    for _, _, run in runs:
        y_pred = as_errors(y_true, table[[f"{run}.{label}" for label in labels]])
        counts = _resampled_counts(y_true, y_pred, resamples)
        micro = _prf(*(c.sum(axis=1) for c in counts))
        by_label = _prf(*counts)
        for score in SCORES:
            overall[f"micro_{score}"][run] = micro[score]
            overall[f"macro_{score}"][run] = by_label[score].mean(axis=1)
            for i, label in enumerate(labels):
                per_label[score][(run, label)] = by_label[score][:, i]
    return ({k: pd.DataFrame(v) for k, v in overall.items()}, {k: pd.DataFrame(v) for k, v in per_label.items()})


def add_intervals(scores: pd.DataFrame, samples: dict[str, pd.DataFrame], level: float, key: str | list[str] = "run"
                  ) -> pd.DataFrame:
    """scores with <score>_low and <score>_high after each score: percentile interval of confidence `level`.

    samples: score name -> resamples x runs table; `key`: column(s) of `scores` that identify its columns.
    """
    tail = (1 - level) / 2
    out = scores.copy()
    keys = list(scores[key].itertuples(index=False, name=None)) if isinstance(key, list) else scores[key].tolist()
    for score, table in samples.items():
        bounds = table[keys].quantile([tail, 1 - tail]).to_numpy()
        at = out.columns.get_loc(score) + 1
        out.insert(at, f"{score}_low", bounds[0])
        out.insert(at + 1, f"{score}_high", bounds[1])
    return out


def paired_differences(scores: pd.Series, samples: pd.DataFrame, level: float) -> pd.DataFrame:
    """Compare every pair of runs on one score.

    scores: score of each run (index: run) on the real data. samples: resamples x runs table of that score.
    One row per pair: run_a, run_b, score_a, score_b, difference (a - b), difference_low, difference_high
    (percentile interval), p_value, p_holm, significant (p_holm < 1 - level).
    p_value: two-sided; share of resamples whose difference is at least as far from the observed difference as
    that is from 0 (the bootstrap distribution shifted to the null hypothesis of no difference), counting the real
    data as one more resample, so it is never 0. p_holm: corrected for the number of pairs (Holm).
    """
    tail = (1 - level) / 2
    rows = []
    for a, b in combinations(scores.index, 2):
        observed = scores[a] - scores[b]
        diff = (samples[a] - samples[b]).to_numpy()
        low, high = np.quantile(diff, [tail, 1 - tail])
        # Tolerance: ties must count as "at least as far" despite rounding
        extreme = int((np.abs(diff - observed) >= abs(observed) - 1e-12).sum())
        rows.append({"run_a": a, "run_b": b, "score_a": scores[a], "score_b": scores[b], "difference": observed,
                     "difference_low": low, "difference_high": high, "p_value": (extreme + 1) / (len(diff) + 1)})
    out = pd.DataFrame(rows)
    significant, p_holm, *_ = multipletests(out["p_value"], alpha=1 - level, method="holm")
    return out.assign(p_holm=p_holm, significant=significant)


def baseline_differences(differences: pd.DataFrame, runs: list[tuple[str, str, str]], baseline: str) -> pd.DataFrame:
    """Difference between each summary strategy and the baseline strategy of the same model, for every score.

    differences: output of `paired_differences` with a `score` column (f1_differences.csv). runs: (model,
    summary strategy, run name). baseline: key of the baseline strategy.
    One row per score, model and other strategy, in the order of `runs`: baseline_score, strategy_score, difference
    (strategy - baseline, positive = better than the baseline) and its interval, p_value, p_holm, significant.
    Raises ValueError if a pair of runs is missing or repeated.
    """
    base_run = {model: run for model, strategy, run in runs if strategy == baseline}
    rows = []
    for score, table in differences.groupby("score", sort=False):
        for model, strategy, run in runs:
            if strategy == baseline:
                continue
            base = base_run.get(model)
            pair = table[((table["run_a"] == base) & (table["run_b"] == run))
                         | ((table["run_a"] == run) & (table["run_b"] == base))]
            if len(pair) != 1:
                raise ValueError(f"{score}: {len(pair)} rows compare {run} with {base}, there must be one")
            p = pair.iloc[0]
            if p["run_a"] == run:
                values = (p["score_b"], p["score_a"], p["difference"], p["difference_low"], p["difference_high"])
            else:  # stored as baseline - strategy: change the sign, which swaps the ends of the interval
                values = (p["score_a"], p["score_b"], -p["difference"], -p["difference_high"], -p["difference_low"])
            names = ("baseline_score", "strategy_score", "difference", "difference_low", "difference_high")
            rows.append({"score": score, "model": model, "summary_strategy": strategy, **dict(zip(names, values)),
                         "p_value": p["p_value"], "p_holm": p["p_holm"], "significant": bool(p["significant"])})
    return pd.DataFrame(rows)
