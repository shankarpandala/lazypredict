"""Signed and unsigned model files (issue #638)."""

import shutil
import warnings

import joblib
import numpy as np
import pytest
from sklearn.datasets import make_classification

from lazypredict.Supervised import LazyClassifier
from lazypredict.TimeSeriesForecasting import LazyForecaster

KEY = "secret"


class Payload:
    """Creates a file when it is unpickled, like the exploit in the issue."""

    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return (open, (self.target, "w"))


@pytest.fixture(scope="module")
def data():
    return make_classification(120, 5, random_state=0)


@pytest.fixture(scope="module")
def classifier(data):
    X, y = data
    clf = LazyClassifier(classifiers=["LogisticRegression", "GaussianNB"])
    clf.fit(X[:80], X[80:], y[:80], y[80:])
    return clf


@pytest.fixture(scope="module")
def forecaster():
    y = np.arange(60.0)
    fcst = LazyForecaster(forecasters=["Naive"])
    fcst.fit(y[:50], y[50:])
    return fcst


@pytest.mark.parametrize("key", [KEY, b"\x00\xff"])
def test_signed_round_trip_loads_without_warning(classifier, data, tmp_path, key):
    classifier.save_models(str(tmp_path), key=key)
    fresh = LazyClassifier()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loaded = fresh.load_models(str(tmp_path), key=key)
    assert set(loaded) == {"LogisticRegression", "GaussianNB"}
    np.testing.assert_array_equal(
        fresh.predict(data[0], "GaussianNB"), classifier.predict(data[0], "GaussianNB")
    )


def test_forecaster_round_trip(forecaster, tmp_path):
    forecaster.save_models(str(tmp_path), key=KEY)
    fresh = LazyForecaster()
    assert list(fresh.load_models(str(tmp_path), key=KEY)) == ["Naive"]
    with pytest.raises(ValueError, match="does not match"):
        LazyForecaster().load_models(str(tmp_path), key="other")
    with pytest.warns(UserWarning, match="arbitrary code"):
        LazyForecaster().load_models(str(tmp_path))


def test_loading_without_key_warns_at_the_caller(classifier, tmp_path):
    classifier.save_models(str(tmp_path))
    with pytest.warns(UserWarning, match="arbitrary code") as caught:
        LazyClassifier().load_models(str(tmp_path))
    assert caught[0].filename == __file__


@pytest.mark.parametrize("attack", ["replace", "add"])
def test_payload_is_not_run_when_a_key_is_given(classifier, tmp_path, attack):
    models, marker = tmp_path / "models", tmp_path / "executed"
    classifier.save_models(str(models), key=KEY)
    name = "GaussianNB" if attack == "replace" else "Extra"
    joblib.dump(Payload(str(marker)), models / f"{name}.joblib")

    fresh = LazyClassifier()
    with pytest.raises(ValueError, match="does not match" if attack == "replace" else "not signed"):
        fresh.load_models(str(models), key=KEY)
    assert not marker.exists()
    assert fresh.models == {}

    # Control: the payload does run when the files are not verified.
    with pytest.warns(UserWarning):
        fresh.load_models(str(models))
    assert marker.exists()


def test_signed_files_cannot_be_swapped(classifier, tmp_path):
    classifier.save_models(str(tmp_path), key=KEY)
    for suffix in (".joblib", ".joblib.sig"):
        shutil.copy(tmp_path / f"GaussianNB{suffix}", tmp_path / f"LogisticRegression{suffix}")
    with pytest.raises(ValueError, match="LogisticRegression.joblib does not match"):
        LazyClassifier().load_models(str(tmp_path), key=KEY)


@pytest.mark.parametrize("key, error", [("", ValueError), (b"", ValueError), (123, TypeError)])
def test_invalid_keys(classifier, tmp_path, key, error):
    with pytest.raises(error, match="key must"):
        classifier.save_models(str(tmp_path), key=key)
    with pytest.raises(error, match="key must"):
        LazyClassifier().load_models(str(tmp_path), key=key)
