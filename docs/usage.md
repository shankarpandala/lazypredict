# Usage Guide

## Importing

```python
import lazypredict
```

---

## Classification

Benchmark all available classifiers on a dataset in one call:

```python
from lazypredict.Supervised import LazyClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.5, random_state=123
)

clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
models, predictions = clf.fit(X_train, X_test, y_train, y_test)
print(models)
```

The returned `models` DataFrame is sorted by Balanced Accuracy and includes:
Accuracy, Balanced Accuracy, ROC AUC, F1 Score, and Time Taken.

---

## Regression

```python
from lazypredict.Supervised import LazyRegressor
from sklearn.datasets import load_diabetes
from sklearn.utils import shuffle
import numpy as np

diabetes = load_diabetes()
X, y = shuffle(diabetes.data, diabetes.target, random_state=13)
X = X.astype(np.float32)
offset = int(X.shape[0] * 0.9)
X_train, y_train = X[:offset], y[:offset]
X_test, y_test = X[offset:], y[offset:]

reg = LazyRegressor(verbose=0, ignore_warnings=False, custom_metric=None)
models, predictions = reg.fit(X_train, X_test, y_train, y_test)
print(models)
```

The `models` DataFrame includes: R-Squared, Adjusted R-Squared, RMSE, and Time Taken.

!!! warning "Deprecated class names"
    The old `Regression` and `Classification` class names are deprecated.
    Use `LazyRegressor` and `LazyClassifier` instead.

---

## Time Series Forecasting

`LazyForecaster` benchmarks 20+ statistical, machine-learning, deep-learning,
and foundation models with a single call:

```python
import numpy as np
from lazypredict.TimeSeriesForecasting import LazyForecaster

np.random.seed(42)
t = np.arange(200)
y = 10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / 12) + np.random.normal(0, 1, 200)

y_train, y_test = y[:180], y[180:]

fcst = LazyForecaster(verbose=0, ignore_warnings=True)
scores, predictions = fcst.fit(y_train, y_test)
print(scores)
```

See the [Time Series Forecasting](forecasting.md) page for the full guide.

---

## Common Parameters

All `LazyClassifier`, `LazyRegressor`, and `LazyForecaster` share these options:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `verbose` | int | 0 | Verbosity level (0 = silent) |
| `ignore_warnings` | bool | True | Suppress per-model errors and warnings |
| `custom_metric` | callable | None | Extra metric `f(y_true, y_pred)`; classifiers and regressors also accept a list, and add `CV Mean`/`CV Std` columns with `cv` |
| `predictions` | bool | False | Return per-model predictions DataFrame |
| `random_state` | int | 42 | Random seed |
| `cv` | int or None | None | Cross-validation folds (≥ 2) |
| `timeout` | float or None | None | Max training seconds per model; slow models are interrupted (Linux/macOS, main thread) and listed in `errors` |
| `n_jobs` | int | -1 | Parallel jobs (-1 = all CPUs) |
| `max_models` | int or None | None | Limit number of models trained |
| `use_gpu` | bool | False | Enable GPU acceleration |

Classifier/Regressor-only:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `classifiers` / `regressors` | str or list | `'all'` | Model names (exact, case-sensitive), categories (scikit-learn modules such as `'linear_model'`, `'tree'`, `'svm'`, and `'boosting'`) and/or estimator classes; unknown names raise `ValueError` |
| `exclude_classifiers` / `exclude_regressors` | str, class or list | None | Models, categories or classes to leave out; unknown names raise `ValueError` |
| `categorical_encoder` | str | `'onehot'` | Encoder: `'onehot'`, `'ordinal'`, `'target'`, `'binary'` |
| `tune` | bool | False | Tune top-k models after benchmarking (results in `tuned_scores_`, `tuned_params_`, `tuned_models_`) |
| `tune_top_k` | int | 5 | Number of models to tune |
| `tune_rank_by` | str or None | None | Score that ranks the models for `tune_top_k`, e.g. `'ROC AUC'` or `'RMSE CV Mean'` |
| `tune_metric` | str, callable or None | None | scikit-learn scorer that tuning maximises, e.g. `'roc_auc'` (default: `'balanced_accuracy'` or `'r2'`) |
| `tune_trials` | int | 50 | Optuna trials per model |
| `tune_backend` | str | `'optuna'` | Tuning backend: `'optuna'`, `'sklearn'`, `'flaml'` |

Numeric and boolean columns are imputed and scaled, `object`/`string`/`category`
columns are encoded, and `datetime64` and `timedelta64` columns are converted to
numbers (days since 1970 and seconds) and then imputed and scaled.

---

## Getting Trained Model Objects

Access the fitted model pipelines after calling `fit()`:

```python
reg = LazyRegressor(verbose=0, ignore_warnings=True)
models, predictions = reg.fit(X_train, X_test, y_train, y_test)

# Predict with one model (NumPy arrays and DataFrames are both accepted)
preds = reg.predict(X_test, model_name="RandomForestRegressor")

# Class probabilities (LazyClassifier): a DataFrame with one column per class
# probabilities = clf.predict_proba(X_test, model_name="RandomForestClassifier")

# The fitted scikit-learn pipelines (preprocessor + estimator), keyed by name
model_dict = reg.models
rf = model_dict["RandomForestRegressor"]
```

Each pipeline was fitted on a DataFrame (NumPy input gets the column names
`feature_0`, `feature_1`, ...), so call `reg.predict()` rather than the
pipeline directly when you have NumPy arrays. Calling `fit()` again replaces
`models` and `errors` with the results of the new run.

`reg.save_models(path)` stores the pipelines and `load_models(path)` restores
them. Only load directories you trust, because `.joblib` files can run code when
they are loaded; pass `key=` to both methods to
[sign and verify the files](forecasting.md#saving-and-loading-models).

Pandas `category`, `string` and `str` columns are encoded as categorical
features, like `object` columns. `LazyClassifier` rejects continuous targets
(use `LazyRegressor`) and warns when an integer target has more distinct
values than half the samples.

---

## Comparing Models Statistically

With `cv=`, every model is scored on the same folds. `compare_models()` tests
whether the other models differ from the best one, or from a `baseline` you name:

```python
clf = LazyClassifier(cv=10)
clf.fit(X_train, X_test, y_train, y_test)

clf.compare_models()  # Balanced Accuracy (R-Squared for LazyRegressor)
clf.compare_models(metric="ROC AUC", baseline="LogisticRegression")
```

The result has the `Difference` from the baseline, the `p-value` of a paired
t-test corrected for overlapping training sets (Nadeau and Bengio, 2003), and an
`Adjusted p-value` for the number of models (Holm). Rescaling all fold scores
by the same positive factor changes the units of the means and differences,
but leaves the p-values unchanged. A large p-value does not
show that two models are equally good, and picking the best model as the baseline
from the same scores makes the p-values somewhat optimistic. The score of every
fold is in `clf.cv_fold_scores_`.

---

## TabFM (Foundation Model)

[TabFM](https://github.com/google-research/tabfm) is a pretrained model that uses
the training data as context. Install it with `pip install lazypredict[tabfm]`
(Python 3.11+) and select it by name:

```python
clf = LazyClassifier(classifiers=["TabFM", "RandomForestClassifier"])
```

!!! warning "Non-commercial weights"

    The pretrained weights are licensed for **non-commercial, non-production use
    only**, so `"all"` never includes TabFM. The first use downloads about 6.5 GB
    for classification and as much for regression.

A GPU (`use_gpu=True`) is strongly recommended. Most of the work happens in
`predict()`, which `timeout` does not limit. `save_models()` does not store the
weights; they are loaded again when needed.

---

## GPU Acceleration

Enable GPU with `use_gpu=True`:

```python
clf = LazyClassifier(use_gpu=True, verbose=0, ignore_warnings=True)
models, predictions = clf.fit(X_train, X_test, y_train, y_test)

reg = LazyRegressor(use_gpu=True, verbose=0, ignore_warnings=True)
models, predictions = reg.fit(X_train, X_test, y_train, y_test)

fcst = LazyForecaster(use_gpu=True, verbose=0, ignore_warnings=True)
scores, predictions = fcst.fit(y_train, y_test)
```

Supported GPU backends:

- **XGBoost** (`device="cuda"`)
- **LightGBM** (`device="gpu"`)
- **CatBoost** (`task_type="GPU"`)
- **cuML (RAPIDS)** — GPU-native sklearn replacements (auto-discovered)
- **LSTM / GRU** — PyTorch CUDA
- **TimesFM** — PyTorch CUDA

Falls back to CPU automatically if no CUDA GPU is available.

---

## Command-Line Interface

Lazy Predict ships a CLI for quick benchmarking from a CSV file:

```console
# Classification
lazypredict --task classification --input data.csv --target label

# Regression
lazypredict --task regression --input data.csv --target price --test-size 0.2
```

Options:

| Flag | Description |
|------|-------------|
| `--task` | `classification` or `regression` |
| `--input` | Path to a CSV file |
| `--target` | Column name for the target variable |
| `--test-size` | Fraction for test split (default: 0.2) |
| `--random-state` | Random seed (default: 42) |
| `--version` | Show version |
| `--help` | Show help |

The command exits with status 2 (and a message) for a missing option, an unknown
target column or an invalid `--test-size`, so it can be used in scripts.

---

## Logging Configuration

Configure the `lazypredict` logger to control output:

```python
import logging

# Show info-level messages from all models
logging.getLogger("lazypredict").setLevel(logging.INFO)

# Suppress everything
logging.getLogger("lazypredict").setLevel(logging.ERROR)

# Log to file
handler = logging.FileHandler("lazypredict.log")
logging.getLogger("lazypredict").addHandler(handler)
```

---

## MLflow Integration

Enable automatic experiment tracking by setting `MLFLOW_TRACKING_URI` before running:

```python
import os
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///mlflow.db"

reg = LazyRegressor(verbose=0, ignore_warnings=True)
models, predictions = reg.fit(X_train, X_test, y_train, y_test)
# Metrics and model artifacts are automatically logged to MLflow
```

Each model is logged as its own run, nested under the active run when you
wrap the call in `mlflow.start_run()`. Fitted pipelines are logged as run
artifacts but not registered in the model registry, and `mlflow.autolog()` is
not enabled for you.

View results in the MLflow UI:

```console
mlflow ui
```

For Databricks, MLflow tracking is configured automatically from the environment.
