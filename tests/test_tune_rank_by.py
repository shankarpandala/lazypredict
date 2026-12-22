"""Choosing which models are tuned (issue #644)."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import make_scorer, mean_absolute_error

from lazypredict.Supervised import LazyClassifier, LazyRegressor

REGRESSORS = ["DummyRegressor", "KNeighborsRegressor", "Ridge"]


@pytest.fixture(scope="module")
def regression():
    X, y = make_regression(150, 5, noise=5, random_state=0)
    return X[:100], X[100:], y[:100], y[100:]


def _tuned(estimator, data):
    scores = estimator.fit(*data)[0]
    return scores, list(estimator.tuned_scores_.index)


@pytest.mark.parametrize("column", ["RMSE", "RMSE CV Mean", "mean_absolute_error", "R-Squared"])
def test_best_model_is_tuned_for_errors_and_scores(regression, column):
    reg = LazyRegressor(
        regressors=REGRESSORS, cv=3, custom_metric=mean_absolute_error, tune=True, tune_top_k=1,
        tune_trials=1, tune_backend="sklearn", tune_rank_by=column,
    )
    assert _tuned(reg, regression)[1] == ["Ridge"]


def test_custom_metric_changes_the_selection(regression):
    def prefers_constant_predictions(y_true, y_pred):
        return -np.std(y_pred)

    options = dict(regressors=REGRESSORS, tune=True, tune_top_k=1, tune_trials=1, tune_backend="sklearn",
                   custom_metric=prefers_constant_predictions)
    scores, tuned = _tuned(LazyRegressor(**options), regression)
    assert tuned == ["Ridge"]
    ranked_scores, tuned = _tuned(
        LazyRegressor(**options, tune_rank_by="prefers_constant_predictions"), regression
    )
    assert tuned == ["DummyRegressor"]
    assert list(ranked_scores.index) == list(scores.index)  # the returned table keeps its order


def test_models_without_the_score_come_last():
    X, y = make_classification(150, 5, random_state=0)

    def nan_unless_constant(y_true, y_pred):
        return np.nan if len(set(y_pred)) > 1 else 0.1

    clf = LazyClassifier(
        classifiers=["LogisticRegression", "DummyClassifier"], custom_metric=nan_unless_constant,
        tune=True, tune_top_k=1, tune_trials=1, tune_backend="sklearn",
        tune_rank_by="nan_unless_constant",
    )
    assert _tuned(clf, (X[:100], X[100:], y[:100], y[100:]))[1] == ["DummyClassifier"]


@pytest.mark.parametrize("column", ["rmse", "Accuracy", "R-Squared CV Mean", "Time Taken"])
def test_unknown_columns_raise_before_training(column):
    with pytest.raises(ValueError, match="tune_rank_by must be one of"):
        LazyRegressor(tune_rank_by=column)


@pytest.mark.parametrize("backend", ["sklearn", "optuna", "flaml"])
@pytest.mark.parametrize("as_callable", [False, True])
def test_tune_metric_is_the_reported_score(regression, backend, as_callable):
    if backend != "sklearn":
        pytest.importorskip(backend)
    metric = make_scorer(mean_absolute_error, greater_is_better=False) if as_callable else "neg_mean_absolute_error"
    reg = LazyRegressor(
        regressors=["KNeighborsRegressor"], tune=True, tune_trials=2, tune_timeout=5,
        tune_backend=backend, tune_metric=metric,
    )
    _tuned(reg, regression)
    row = reg.tuned_scores_.loc["KNeighborsRegressor"]
    assert row["Status"] == "tuned"
    assert row["Best Score"] < 0  # a negated error; R2 is positive here


def test_unknown_tune_metric_raises_before_training():
    with pytest.raises(ValueError, match="not_a_scorer"):
        LazyRegressor(tune_metric="not_a_scorer")
