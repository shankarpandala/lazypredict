"""The optional TabFM wrapper (issue #573), tested without the pretrained weights."""

import pickle
import sys
import types

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge

from lazypredict import Supervised
from lazypredict.config import get_gpu_model_params
from lazypredict.foundation import TabFMClassifier, TabFMRegressor, _TabFMBase
from lazypredict.Supervised import LazyClassifier, LazyRegressor


@pytest.fixture
def fake_tabfm(monkeypatch):
    """A ``tabfm`` package with the real one's interface and no weights."""
    module = types.ModuleType("tabfm")
    module.loads = []

    def load(model_type, checkpoint_path=None, *, device=None):
        module.loads.append((model_type, checkpoint_path, device))
        return "weights"

    def estimator(base):
        class Estimator(base):
            def __init__(self, model, n_estimators=32, random_state=42):
                super().__init__()
                self.model, self.n_estimators, self.random_state = model, n_estimators, random_state

            def predict(self, X):
                assert self.model == "weights"
                return super().predict(X)

        # Picklable by reference, like a class of an installed package.
        Estimator.__module__, Estimator.__qualname__ = "tabfm", f"Fake{base.__name__}"
        setattr(module, Estimator.__qualname__, Estimator)
        return Estimator

    module.TabFMClassifier = estimator(LogisticRegression)
    module.TabFMRegressor = estimator(Ridge)
    module.tabfm_v1_0_0_pytorch = types.SimpleNamespace(load=load)
    monkeypatch.setitem(sys.modules, "tabfm", module)
    monkeypatch.setattr(_TabFMBase, "_license_notice_shown", False)
    monkeypatch.setattr(Supervised, "OPT_IN_CLASSIFIERS", [("TabFM", TabFMClassifier)])
    monkeypatch.setattr(Supervised, "OPT_IN_REGRESSORS", [("TabFM", TabFMRegressor)])
    return module


def _split(X, y):
    return X[:80], X[80:], y[:80], y[80:]


def test_never_part_of_all(fake_tabfm):
    for estimator in (LazyClassifier(), LazyRegressor()):
        assert "TabFM" not in dict(estimator._get_estimator_list())


def test_classifier_by_name(fake_tabfm, caplog):
    X, y = make_classification(120, 5, random_state=0)
    clf = LazyClassifier(classifiers=["TabFM", "GaussianNB"], cv=3, random_state=7)
    scores, _ = clf.fit(*_split(X, np.array(["no", "yes"])[y]))
    assert clf.errors == {}
    assert scores.loc["TabFM"].notna().all()
    assert {task for task, *_ in fake_tabfm.loads} == {"classification"}
    assert clf.models["TabFM"][-1].estimator_.random_state == 7
    assert caplog.text.count("non-commercial, non-production") == 1  # once, not once per fold


def test_regressor_by_name(fake_tabfm):
    reg = LazyRegressor(regressors="TabFM")
    scores, _ = reg.fit(*_split(*make_regression(120, 4, random_state=0)))
    assert list(scores.index) == ["TabFM"] and scores.loc["TabFM", "R-Squared"] > 0.9
    assert fake_tabfm.loads == [("regression", None, None)]


def test_saved_models_do_not_contain_the_weights(fake_tabfm):
    X, y = make_classification(100, 5, random_state=0)
    model = TabFMClassifier(checkpoint_path="/weights").fit(X, y)
    content = pickle.dumps(model)
    assert b"weights" not in content.replace(b"/weights", b"")
    assert model.estimator_.model == "weights"  # the original still works
    np.testing.assert_array_equal(pickle.loads(content).predict(X), model.predict(X))
    assert fake_tabfm.loads == [("classification", "/weights", None)] * 2


def test_backend_and_device(fake_tabfm):
    X, y = make_classification(50, 4, random_state=0, n_informative=2, n_redundant=0)
    clone(TabFMClassifier(device="cuda")).fit(X, y)
    assert fake_tabfm.loads == [("classification", None, "cuda")]
    with pytest.raises(ImportError, match=r"no usable jax backend.*lazypredict\[tabfm\]"):
        TabFMClassifier(backend="jax").fit(X, y)
    with pytest.raises(ValueError, match="backend must be"):
        TabFMClassifier(backend="numpy").fit(X, y)


def test_gpu_params(monkeypatch):
    monkeypatch.setattr("lazypredict.config.is_gpu_available", lambda: True)
    assert get_gpu_model_params(TabFMRegressor, use_gpu=True) == {"device": "cuda"}
