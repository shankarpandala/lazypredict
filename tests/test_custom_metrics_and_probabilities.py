"""Several custom metrics, their cross-validation, and class probabilities (PR #642)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error

from lazypredict.Supervised import LazyClassifier, LazyRegressor


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(240, 6, n_informative=4, n_classes=3, random_state=0)
    return X[:160], X[160:], y[:160], y[160:]


def _broken(y_true, y_pred):
    raise RuntimeError("boom")


def test_metrics_match_the_built_in_columns(data):
    clf = LazyClassifier(
        classifiers=["GaussianNB", "SVC"], cv=3, custom_metric=[accuracy_score, balanced_accuracy_score]
    )
    scores, _ = clf.fit(*data)
    for custom, builtin in [("accuracy_score", "Accuracy"), ("balanced_accuracy_score", "Balanced Accuracy")]:
        for suffix in ("", " CV Mean", " CV Std"):
            np.testing.assert_allclose(scores[custom + suffix], scores[builtin + suffix])
    assert clf.compare_models(metric="accuracy_score").attrs["metric"] == "accuracy_score"


def test_failing_metric_does_not_affect_the_others(data):
    reg = LazyRegressor(regressors=["Ridge"], cv=3, custom_metric=(_broken, mean_absolute_error))
    row = reg.fit(*data)[0].loc["Ridge"]
    assert row[["_broken", "_broken CV Mean"]].isna().all()
    assert row[["mean_absolute_error", "mean_absolute_error CV Mean", "R-Squared CV Mean"]].notna().all()


def test_repeated_names_get_numbered_columns(data):
    clf = LazyClassifier(
        classifiers=["GaussianNB"], custom_metric=[lambda y, p: 0.25, lambda y, p: 0.75],
        tune_rank_by="<lambda>_2",
    )
    row = clf.fit(*data)[0].loc["GaussianNB"]
    assert (row["<lambda>"], row["<lambda>_2"]) == (0.25, 0.75)


def test_invalid_entries_raise():
    with pytest.raises(TypeError, match="every custom_metric must be callable"):
        LazyClassifier(custom_metric=[accuracy_score, "accuracy"])


def test_predict_proba(data):
    X_train, X_test, y_train, y_test = data
    labels = np.array(["a", "b", "c"])
    clf = LazyClassifier(classifiers=["GaussianNB", "LinearSVC", "LogisticRegression"])
    clf.fit(X_train, X_test, labels[y_train], labels[y_test])

    probabilities = clf.predict_proba(X_test)
    assert set(probabilities) == {"GaussianNB", "LogisticRegression"}  # LinearSVC has none
    frame = pd.DataFrame(X_test, index=range(100, 100 + len(X_test)))
    one = clf.predict_proba(frame, model_name="GaussianNB")
    assert list(one.columns) == ["a", "b", "c"] and one.index[0] == 100
    np.testing.assert_allclose(one.sum(axis=1), 1)
    np.testing.assert_array_equal(one.idxmax(axis=1), clf.predict(X_test, "GaussianNB"))


def test_predict_proba_errors(data):
    clf = LazyClassifier(classifiers=["LinearSVC"])
    with pytest.raises(ValueError, match="fit"):
        clf.predict_proba(data[1])
    clf.fit(*data)
    with pytest.raises(ValueError, match="does not provide class probabilities"):
        clf.predict_proba(data[1], model_name="LinearSVC")
    with pytest.raises(ValueError, match="not found"):
        clf.predict_proba(data[1], model_name="SVC")
