import numpy as np
import pandas as pd
import pytest

from benchmark_analysis.metrics.bootstrap import (
    Resamples, add_intervals, bootstrap_classification, bootstrap_detection, draw_resamples, issue_ids,
    paired_differences)
from benchmark_analysis.metrics.scores import classification_scores, detection_scores

RUNS = [("m", "a", "m-a"), ("m", "b", "m-b")]
LABELS = ["x", "y"]


@pytest.fixture
def issues():
    return pd.Series(np.repeat(np.arange(20), 3)).map("issue{}".format)


@pytest.fixture
def detection():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y_true": rng.integers(0, 2, 60)})
    for _, _, run in RUNS:
        df[run] = pd.array(rng.integers(0, 2, 60), dtype="Int64")
    df.loc[[0, 7], "m-b"] = pd.NA  # invalid outputs
    return df


@pytest.fixture
def classification():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({f"true_{label}": rng.integers(0, 2, 60) for label in LABELS})
    for _, _, run in RUNS:
        for label in LABELS:
            df[f"{run}.{label}"] = pd.array(rng.integers(0, 2, 60), dtype="Int64")
    df.loc[3, ["m-a.x", "m-a.y"]] = pd.NA
    return df


def resampled_pages(resamples: Resamples, i: int) -> np.ndarray:
    """Page positions of resample i, written out."""
    return np.repeat(np.arange(len(resamples.codes)), resamples.draws[i][resamples.codes].astype(int))


def test_issue_ids():
    names = pd.Series(["hoy_1980_10_07_page_0001_MER", "hoy_1980_10_07_page_0002", "hoy_1935_04_00_page_0117"])
    assert issue_ids(names).tolist() == ["hoy_1980_10_07", "hoy_1980_10_07", "hoy_1935_04_00"]
    with pytest.raises(ValueError, match="without an issue"):
        issue_ids(pd.Series(["other"]))


def test_draw_resamples(issues):
    r = draw_resamples(issues, 50, seed=1)
    assert r.draws.shape == (50, 20) and (r.draws.sum(axis=1) == 20).all()
    assert (r.draws == draw_resamples(issues, 50, seed=1).draws).all()


def test_bootstrap_detection_matches_scores_of_resampled_pages(detection, issues):
    r = draw_resamples(issues, 5, seed=1)
    samples = bootstrap_detection(detection, RUNS, r)
    for i in range(5):
        expected = detection_scores(detection.iloc[resampled_pages(r, i)], RUNS).set_index("run")
        for score, table in samples.items():
            assert table.loc[i].tolist() == pytest.approx(expected.loc[table.columns, score].tolist())


def test_bootstrap_classification_matches_scores_of_resampled_pages(classification, issues):
    r = draw_resamples(issues, 5, seed=1)
    overall, per_label = bootstrap_classification(classification, RUNS, LABELS, r)
    for i in range(5):
        exp_overall, exp_label = classification_scores(classification.iloc[resampled_pages(r, i)], RUNS, LABELS)
        for score, table in overall.items():
            assert table.loc[i].tolist() == pytest.approx(exp_overall.set_index("run")[score].tolist())
        for score, table in per_label.items():
            assert table.loc[i].tolist() == pytest.approx(exp_label.set_index(["run", "label"])[score].tolist())


def test_add_intervals():
    samples = {"f1": pd.DataFrame({"m-a": np.linspace(0, 1, 101), "m-b": np.full(101, 0.3)})}
    out = add_intervals(pd.DataFrame({"run": ["m-b", "m-a"], "f1": [0.3, 0.5], "z": 0}), samples, 0.9)
    assert out.columns.tolist() == ["run", "f1", "f1_low", "f1_high", "z"]
    assert out[["f1_low", "f1_high"]].to_numpy().ravel().tolist() == pytest.approx([0.3, 0.3, 0.05, 0.95])


def test_paired_differences():
    noise = np.random.default_rng(0).normal(0, 0.1, 999)
    # b is always 0.05 below a: clear in a paired comparison, although their intervals overlap; c equals a
    samples = pd.DataFrame({"a": 0.5 + noise, "b": 0.45 + noise, "c": 0.5 + noise})
    out = paired_differences(pd.Series({"a": 0.5, "b": 0.45, "c": 0.5}), samples, 0.95).set_index(["run_a", "run_b"])
    ab, ac = out.loc[("a", "b")], out.loc[("a", "c")]
    assert ab[["difference", "difference_low", "difference_high"]].tolist() == pytest.approx([0.05] * 3)
    assert ac["p_value"] == 1 and not ac["significant"]


def test_paired_differences_p_values():
    # Differences around the observed 0.2: |d - 0.2| >= 0.2 in 2 of 9 resamples
    diff = np.array([0.2, 0.2, 0.2, 0.1, 0.3, 0.15, 0.25, 0.0, 0.45])
    samples = pd.DataFrame({"a": diff, "b": np.zeros(9), "c": np.zeros(9)})
    out = paired_differences(pd.Series({"a": 0.2, "b": 0.0, "c": 0.0}), samples, 0.95)
    assert out["p_value"].tolist() == pytest.approx([0.3, 0.3, 1])
    assert out["p_holm"].tolist() == pytest.approx([0.9, 0.9, 1])  # smallest x 3 pairs
