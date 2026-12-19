"""Selecting models by name or class (issue #583)."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from lazypredict.Supervised import LazyClassifier, LazyRegressor


@pytest.fixture
def binary_data():
    rng = np.random.RandomState(0)
    X = rng.randn(80, 3)
    y = (X[:, 0] > 0).astype(int)
    return X[:60], X[60:], y[:60], y[60:]


def test_single_string_selects_exactly_that_model(binary_data):
    scores, _ = LazyClassifier(classifiers="LinearSVC").fit(*binary_data)
    assert list(scores.index) == ["LinearSVC"]  # not SVC as well


def test_unknown_name_raises_with_suggestion(binary_data):
    with pytest.raises(ValueError, match="RandomForest.*did you mean 'RandomForestClassifier'"):
        LazyClassifier(classifiers=["RandomForest"]).fit(*binary_data)


def test_unknown_regressor_name_raises(binary_data):
    with pytest.raises(ValueError, match="Unknown regressor name"):
        LazyRegressor(regressors=["NotAModel"]).fit(*binary_data)


@pytest.mark.parametrize(
    "selection",
    [
        ["LogisticRegression", DecisionTreeClassifier],
        [DecisionTreeClassifier, "LogisticRegression"],
    ],
)
def test_mixed_names_and_classes(binary_data, selection):
    scores, _ = LazyClassifier(classifiers=selection).fit(*binary_data)
    assert set(scores.index) == {"LogisticRegression", "DecisionTreeClassifier"}


def test_duplicates_are_trained_once(binary_data):
    clf = LazyClassifier(classifiers=["LogisticRegression", LogisticRegression])
    scores, _ = clf.fit(*binary_data)
    assert list(scores.index) == ["LogisticRegression"]


def test_instances_are_rejected(binary_data):
    with pytest.raises(ValueError, match="not instances"):
        LazyRegressor(regressors=[LinearRegression()]).fit(*binary_data)


def test_all_and_empty_selection(binary_data):
    clf = LazyClassifier(classifiers=[])
    scores, _ = clf.fit(*binary_data)
    assert scores.empty
    assert len(LazyClassifier()._get_estimator_list()) > 10


def test_exclude_classifiers_by_name(binary_data):
    baseline = set(LazyClassifier()._get_estimator_list())
    assert len(baseline) > 5  # sanity: there are models to drop
    scores, _ = LazyClassifier(
        exclude_classifiers=["LogisticRegression", "DecisionTreeClassifier"]
    ).fit(*binary_data)
    assert "LogisticRegression" not in scores.index
    assert "DecisionTreeClassifier" not in scores.index
    # Some baseline models may fail to fit on this synthetic data and won't
    # appear in `scores`; the requirement is just that the named models are
    # absent and that the result is shorter than the unfiltered run.
    default_scores, _ = LazyClassifier().fit(*binary_data)
    assert len(scores) < len(default_scores)


def test_exclude_regressors_by_class():
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    data = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.5, random_state=0
    )
    scores, _ = LazyRegressor(
        exclude_regressors=[LinearRegression]
    ).fit(X_train, X_test, y_train, y_test)
    assert "LinearRegression" not in scores.index
    assert len(scores) >= 1


def test_exclude_unknown_is_silently_ignored(binary_data):
    scores, _ = LazyClassifier(
        exclude_classifiers=["NotARealClassifier", "LogisticRegression"]
    ).fit(*binary_data)
    assert "LogisticRegression" not in scores.index
    assert len(scores) >= 1


def test_exclude_invalid_type_raises(binary_data):
    with pytest.raises(ValueError, match="exclude_classifiers"):
        LazyClassifier(exclude_classifiers=123).fit(*binary_data)
    with pytest.raises(ValueError, match="not instances"):
        LazyClassifier(exclude_classifiers=[LinearRegression()]).fit(*binary_data)


def test_exclude_all_string_means_no_exclusion(binary_data):
    scores, _ = LazyClassifier(exclude_classifiers="all").fit(*binary_data)
    default_scores, _ = LazyClassifier().fit(*binary_data)
    assert list(scores.index) == list(default_scores.index)


def test_exclude_none_means_no_exclusion(binary_data):
    scores, _ = LazyClassifier(exclude_classifiers=None).fit(*binary_data)
    default_scores, _ = LazyClassifier().fit(*binary_data)
    assert list(scores.index) == list(default_scores.index)


def test_exclude_combined_with_include(binary_data):
    # Include narrows to a known small set, then exclude removes one.

    scores, _ = LazyClassifier(
        classifiers=["LinearSVC", "LogisticRegression"],
        exclude_classifiers="LinearSVC",
    ).fit(*binary_data)
    assert list(scores.index) == ["LogisticRegression"]


def test_exclude_combined_with_class(binary_data):
    scores, _ = LazyClassifier(
        exclude_classifiers=[DecisionTreeClassifier],
    ).fit(*binary_data)
    assert "DecisionTreeClassifier" not in scores.index
    assert len(scores) >= 1
