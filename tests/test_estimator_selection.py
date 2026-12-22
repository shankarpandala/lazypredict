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


@pytest.mark.parametrize(
    "excluded",
    [
        "LogisticRegression",
        LogisticRegression,
        ["LogisticRegression"],
        [LogisticRegression, "SVC"],  # excluding a model that was not selected is fine
    ],
)
def test_exclude_by_name_or_class(binary_data, excluded):
    selection = ["LogisticRegression", "DecisionTreeClassifier"]
    clf = LazyClassifier(classifiers=selection, exclude_classifiers=excluded)
    scores, _ = clf.fit(*binary_data)
    assert list(scores.index) == ["DecisionTreeClassifier"]


def test_exclude_from_all_runs_before_max_models(binary_data):
    first, second = (name for name, _ in LazyRegressor()._get_estimator_list()[:2])
    seen = []
    LazyRegressor(
        exclude_regressors=first, max_models=1, progress_callback=lambda name, *_: seen.append(name)
    ).fit(*binary_data)
    assert seen == [second]


@pytest.mark.parametrize(
    "excluded, message",
    [
        (["LogisticRegresion"], "did you mean 'LogisticRegression'"),
        ("all", "would leave no classifier"),
        ([LogisticRegression()], "not instances"),
    ],
)
def test_invalid_exclusions_raise(binary_data, excluded, message):
    with pytest.raises(ValueError, match=message):
        LazyClassifier(exclude_classifiers=excluded).fit(*binary_data)


def test_user_defined_classes_can_be_excluded_by_name(binary_data):
    class MyModel(LogisticRegression):
        pass

    clf = LazyClassifier(classifiers=[MyModel, "LinearSVC"], exclude_classifiers="MyModel")
    assert list(clf.fit(*binary_data)[0].index) == ["LinearSVC"]


def test_select_and_exclude_categories(binary_data):
    clf = LazyClassifier(classifiers=["svm", "GaussianNB", "tree"], exclude_classifiers=["tree", "NuSVC"])
    assert set(clf.fit(*binary_data)[0].index) == {"LinearSVC", "SVC", "GaussianNB"}


def test_boosting_category_spans_packages():
    names = {name for name, _ in LazyRegressor(regressors="boosting")._get_estimator_list()}
    assert {"AdaBoostRegressor", "GradientBoostingRegressor", "HistGradientBoostingRegressor"} <= names
    assert "RandomForestRegressor" not in names
    everything = {name for name, _ in LazyRegressor()._get_estimator_list()}
    optional = {"XGBRegressor", "LGBMRegressor", "CatBoostRegressor", "PerpetualBooster"}
    assert optional & everything <= names


def test_unknown_category_is_suggested():
    with pytest.raises(ValueError, match="did you mean 'linear_model'.*Categories:"):
        LazyClassifier(classifiers="linear_models")._get_estimator_list()
