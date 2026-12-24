"""Forecast metrics should compare one prediction per observation."""

import pytest

from lazypredict.metrics import (
    compute_forecast_metrics,
    mean_absolute_scaled_error,
)


@pytest.mark.parametrize("column_first", [True, False])
def test_forecast_metrics_accept_single_column(column_first):
    column = [[1.0], [2.0]]
    flat = [1.0, 2.0]
    actual, predicted = (column, flat) if column_first else (flat, column)
    train = [1.0, 2.0, 3.0]

    assert mean_absolute_scaled_error(actual, predicted, train) == 0
    assert compute_forecast_metrics(actual, predicted, train) == (
        compute_forecast_metrics(flat, flat, train)
    )


def test_multi_target_metrics_keep_per_target_scales():
    actual = [[1.0, 100.0], [2.0, 101.0]]
    predicted = [[2.0, 100.0], [3.0, 101.0]]
    train = [[1.0, 100.0], [2.0, 101.0], [3.0, 102.0]]

    metrics = compute_forecast_metrics(actual, predicted, train)
    assert metrics["mase"] == pytest.approx(0.5)
    assert metrics["r_squared"] == pytest.approx(-1.0)
