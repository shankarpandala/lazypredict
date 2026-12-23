"""Prediction-time features must match training-time features (issue #597)."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from lazypredict.TimeSeriesForecasting import LazyForecaster
from lazypredict.ts_preprocessing import create_lag_features, recursive_forecast


class _RecordingEstimator:
    def __init__(self):
        self.rows = []

    def predict(self, X):
        self.rows.append(np.asarray(X)[0].copy())
        return np.zeros(1)


class _IdentityScaler(StandardScaler):
    def transform(self, X, copy=None):
        return np.asarray(X, dtype=float)


def test_recursive_forecast_rebuilds_the_training_feature_row():
    y = np.random.default_rng(0).normal(size=60).cumsum()
    n_lags, n_rolling = 3, (3, 7)
    X_train, _ = create_lag_features(y, n_lags, n_rolling)

    # Features for the last training target are built from y[:-1].
    recorder = _RecordingEstimator()
    recursive_forecast(recorder, _IdentityScaler(), y[:-1], 1, n_lags, n_rolling)
    np.testing.assert_allclose(recorder.rows[0], X_train[-1])


def test_rolling_window_of_one_keeps_the_training_rows():
    # The sample std of one value is NaN, which used to drop every training row.
    y = np.random.default_rng(0).normal(size=60).cumsum()
    n_lags, n_rolling = 3, (1, 7)
    X_train, y_target = create_lag_features(y, n_lags, n_rolling)
    assert X_train.shape == (len(y) - 7, n_lags + 2 * len(n_rolling) + 1)
    np.testing.assert_array_equal(y_target, y[7:])

    recorder = _RecordingEstimator()
    recursive_forecast(recorder, _IdentityScaler(), y[:-1], 1, n_lags, n_rolling)
    np.testing.assert_allclose(recorder.rows[0], X_train[-1])


def test_forecaster_trains_ml_models_with_a_rolling_window_of_one():
    y = np.random.default_rng(0).normal(size=80).cumsum()
    forecaster = LazyForecaster(forecasters=["Ridge_TS"], n_rolling=(1, 7), seasonal_period=1)
    scores, _ = forecaster.fit(y[:70], y[70:])
    assert forecaster.errors == {}
    assert list(scores.index) == ["Ridge_TS"]
