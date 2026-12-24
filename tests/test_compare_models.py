"""Statistical comparison of cross-validated models (issue #640)."""

import numpy as np
import pytest
from scipy import stats
from sklearn.datasets import make_classification, make_regression

from lazypredict.comparison import _holm, corrected_paired_ttest
from lazypredict.Supervised import LazyClassifier, LazyRegressor


def _split(X, y):
    n = len(X) * 2 // 3
    return X[:n], X[n:], y[:n], y[n:]


@pytest.fixture(scope="module")
def classifier():
    clf = LazyClassifier(
        classifiers=["LogisticRegression", "GaussianNB", "DummyClassifier", "Perceptron"], cv=5
    )
    X, y = make_classification(450, 6, random_state=0)
    clf.fit(*_split(X, y))
    return clf


def test_corrected_ttest_matches_the_scaled_paired_ttest():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.8, 0.05, 10), rng.normal(0.77, 0.05, 10)
    t = stats.ttest_rel(a, b).statistic * np.sqrt((1 / 10) / (1 / 10 + 1 / 9))
    assert corrected_paired_ttest(a, b) == pytest.approx(2 * stats.t.sf(abs(t), 9))
    assert corrected_paired_ttest(a, b) > stats.ttest_rel(a, b).pvalue


def test_corrected_ttest_without_variance():
    same = np.array([0.5, 0.6, 0.7])
    assert corrected_paired_ttest(same, same) == 1.0
    assert corrected_paired_ttest(same, same - 0.25) == 0.0
    assert np.isnan(corrected_paired_ttest(same, np.array([0.5, np.nan, 0.7])))


def test_corrected_ttest_is_independent_of_score_units():
    scores = np.array([3., 5., 2., 7.])
    baseline = np.array([2., 3., 3., 4.])
    expected = corrected_paired_ttest(scores, baseline)
    assert 0 < expected < 1
    assert corrected_paired_ttest(scores * 1e-12, baseline * 1e-12) == pytest.approx(expected)


def test_corrected_ttest_with_a_small_constant_difference():
    assert corrected_paired_ttest(np.full(4, 1e-12), np.zeros(4)) == 0.0


def test_holm():
    adjusted = _holm(np.array([0.04, 0.01, np.nan, 0.03]))
    np.testing.assert_allclose(adjusted, [0.06, 0.03, np.nan, 0.06])


def test_compare_with_the_best_model(classifier):
    result = classifier.compare_models()
    baseline = result.attrs["baseline"]
    assert result.attrs["metric"] == "Balanced Accuracy"
    assert baseline not in result.index and len(result) == 3
    assert (result["Difference"] <= 0).all()
    assert result["Mean"].is_monotonic_decreasing
    assert result.loc["DummyClassifier", "Adjusted p-value"] < 0.01
    assert (result["Adjusted p-value"] >= result["p-value"]).all()


def test_fold_scores_match_the_reported_means(classifier):
    result = classifier.compare_models(metric="Accuracy", baseline="GaussianNB")
    folds = classifier.cv_fold_scores_["Perceptron"]["Accuracy"]
    assert len(folds) == 5
    assert result.loc["Perceptron", "Mean"] == pytest.approx(folds.mean())


def test_regression_error_metric_ranks_the_lowest_first():
    reg = LazyRegressor(regressors=["DummyRegressor", "Ridge", "KNeighborsRegressor"], cv=4)
    scores, _ = reg.fit(*_split(*make_regression(200, 4, noise=3, random_state=0)))
    result = reg.compare_models(metric="RMSE")
    assert result.attrs["baseline"] == "Ridge"
    assert (result["Difference"] > 0).all()
    assert result.loc["DummyRegressor", "Mean"] == pytest.approx(
        scores.loc["DummyRegressor", "RMSE CV Mean"]
    )


def test_single_model_gives_an_empty_table():
    clf = LazyClassifier(classifiers=["GaussianNB"], cv=3)
    clf.fit(*_split(*make_classification(90, 4, random_state=0)))
    assert clf.compare_models().empty


def test_invalid_requests(classifier):
    with pytest.raises(ValueError, match="cv="):
        LazyClassifier().compare_models()
    with pytest.raises(ValueError, match="metric must be one of"):
        classifier.compare_models(metric="RMSE")
    with pytest.raises(ValueError, match="baseline must be one of"):
        classifier.compare_models(baseline="SVC")
