"""Models that could never work in the default lists (issue #643)."""

import logging

import numpy as np
import pytest
from sklearn.datasets import load_diabetes, make_classification
from sklearn.naive_bayes import GaussianNB

from lazypredict.Supervised import CLASSIFIERS, REGRESSORS, LazyClassifier, LazyRegressor


def test_meta_estimators_are_not_default_classifiers():
    names = {name for name, _ in CLASSIFIERS}
    assert not names & {
        "FixedThresholdClassifier",
        "SelfTrainingClassifier",
        "StackingClassifier",
        "TunedThresholdClassifierCV",
    }


@pytest.mark.parametrize("name, model_class", CLASSIFIERS + REGRESSORS)
def test_default_models_need_no_arguments(name, model_class):
    model_class()


def test_roc_auc_warning_names_the_model(caplog):
    class NanProbabilities(GaussianNB):
        def predict_proba(self, X):
            return np.full((len(X), 2), np.nan)

    X, y = make_classification(100, 5, random_state=0)
    clf = LazyClassifier(classifiers=[NanProbabilities], ignore_warnings=False)
    with caplog.at_level(logging.WARNING, logger="lazypredict"):
        clf.fit(X[:70], X[70:], y[:70], y[70:])
    assert "ROC AUC couldn't be calculated for NanProbabilities" in caplog.text


@pytest.mark.parametrize("by_name", [True, False])
@pytest.mark.parametrize("labels", [None, np.array(["no", "yes"]), np.array(["a", "b", "c"])])
def test_perpetual_classifier(by_name, labels):
    perpetual = pytest.importorskip("perpetual")
    X, y = make_classification(
        300, 8, n_informative=5, n_classes=2 if labels is None else len(labels), random_state=0
    )
    y = y if labels is None else labels[y]
    selection = ["PerpetualBooster" if by_name else perpetual.PerpetualBooster]
    clf = LazyClassifier(classifiers=selection, cv=3)
    scores, _ = clf.fit(X[:200], X[200:], y[:200], y[200:])
    assert clf.errors == {}
    assert scores.loc["PerpetualBooster", "Accuracy"] > 0.6
    assert scores.loc["PerpetualBooster"].notna().all()


@pytest.mark.parametrize("by_name", [True, False])
def test_perpetual_regressor_uses_a_regression_objective(by_name):
    perpetual = pytest.importorskip("perpetual")
    X, y = load_diabetes(return_X_y=True)
    selection = ["PerpetualBooster" if by_name else perpetual.PerpetualBooster]
    reg = LazyRegressor(regressors=selection, cv=3)
    scores, _ = reg.fit(X[:300], X[300:], y[:300], y[300:])
    assert reg.errors == {}
    assert scores.loc["PerpetualBooster", "R-Squared"] > 0.3
    # A classifier would only predict target values seen in training.
    assert not np.isin(reg.predict(X[300:], "PerpetualBooster"), y[:300]).all()
