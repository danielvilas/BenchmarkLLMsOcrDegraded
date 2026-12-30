# References

Literature behind the methods used in this project.

## Bootstrap

`scripts/06_f1_scores.py` computes the confidence intervals of the scores and compares every pair of runs with a
paired bootstrap that resamples whole issues (code in
[`metrics/bootstrap.py`](benchmark_analysis/src/benchmark_analysis/metrics/bootstrap.py)).

| Use it to support | Authors (year) | Title | Published in | DOI / link |
|---|---|---|---|---|
| Bootstrap confidence intervals | Efron & Tibshirani (1986) | Bootstrap Methods for Standard Errors, Confidence Intervals, and Other Measures of Statistical Accuracy | *Statistical Science* 1(1), 54–75 | [10.1214/ss/1177013815](https://doi.org/10.1214/ss/1177013815) |
| Paired bootstrap in NLP | Berg-Kirkpatrick, Burkett & Klein (2012) | An Empirical Investigation of Statistical Significance in NLP | EMNLP-CoNLL 2012, 995–1005 | [D12-1091](https://aclanthology.org/D12-1091/) |
| Resampling by issue | Field & Welsh (2007) | Bootstrapping Clustered Data | *Journal of the Royal Statistical Society Series B* 69(3), 369–390 | [10.1111/j.1467-9868.2007.00593.x](https://doi.org/10.1111/j.1467-9868.2007.00593.x) |
| Correction for multiple comparisons | Holm (1979) | A Simple Sequentially Rejective Multiple Test Procedure | *Scandinavian Journal of Statistics* 6(2), 65–70 | [JSTOR 4615733](https://www.jstor.org/stable/4615733) |
| Choosing a test in NLP | Dror, Baumer, Shlomov & Reichart (2018) | The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing | ACL 2018 (Vol. 1), 1383–1392 | [10.18653/v1/P18-1128](https://doi.org/10.18653/v1/P18-1128) |
| Why F1 needs resampling tests | Yeh (2000) | More accurate tests for the statistical significance of result differences | COLING 2000 (Vol. 2), 947–953 | [10.3115/992730.992783](https://doi.org/10.3115/992730.992783) |
| Error bars for LLM evaluation | Miller (2024) | Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations | arXiv preprint | [10.48550/arXiv.2411.00640](https://doi.org/10.48550/arXiv.2411.00640) |
| McNemar's test (not implemented yet) | Dietterich (1998) | Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms | *Neural Computation* 10(7), 1895–1923 | [10.1162/089976698300017197](https://doi.org/10.1162/089976698300017197) |
| Formula-based alternative (not used) | Takahashi, Yamamoto, Kuchiba & Koyama (2022) | Confidence interval for micro-averaged F1 and macro-averaged F1 scores | *Applied Intelligence* 52(5), 4961–4972 | [10.1007/s10489-021-02635-5](https://doi.org/10.1007/s10489-021-02635-5) |

## Micro and macro F1

`scripts/06_f1_scores.py` reports the multi-label classification with micro and macro F1 (code in
[`metrics/scores.py`](benchmark_analysis/src/benchmark_analysis/metrics/scores.py)). Micro F1 pools the true
positives, false positives and false negatives of all labels before computing one F1, so the frequent labels weigh
most. Macro F1 is the unweighted mean of the per-label F1 scores (scikit-learn's `average="macro"`), so the rare
label energy weighs as much as the others.

| Use it to support | Authors (year) | Title | Published in | DOI / link |
|---|---|---|---|---|
| Micro and macro averaging in multi-label learning | Zhang & Zhou (2014) | A Review on Multi-Label Learning Algorithms | *IEEE Transactions on Knowledge and Data Engineering* 26(8), 1819–1837 | [10.1109/TKDE.2013.39](https://doi.org/10.1109/TKDE.2013.39) |
| Definitions of micro and macro measures | Sokolova & Lapalme (2009) | A systematic analysis of performance measures for classification tasks | *Information Processing & Management* 45(4), 427–437 | [10.1016/j.ipm.2009.03.002](https://doi.org/10.1016/j.ipm.2009.03.002) |
| Which macro F1 is reported (mean of per-label F1) | Opitz & Burst (2019) | Macro F1 and Macro F1 | arXiv preprint | [10.48550/arXiv.1911.03347](https://doi.org/10.48550/arXiv.1911.03347) |
| Practical explanation (not a paper) | scikit-learn developers | Multiclass and multilabel classification (user guide, model evaluation) | scikit-learn documentation | [scikit-learn.org](https://scikit-learn.org/stable/modules/model_evaluation.html#multiclass-and-multilabel-classification) |
