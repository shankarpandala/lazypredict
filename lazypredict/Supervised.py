"""
Supervised Models — LazyClassifier and LazyRegressor for rapid model benchmarking.

Provides LazyClassifier and LazyRegressor classes that train multiple
scikit-learn models with minimal code to quickly identify which algorithms
perform best on a given dataset.
"""
# Author: Shankar Rao Pandala <shankar.pandala@live.com>

import importlib.util
import logging
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, RegressorMixin
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.utils import all_estimators
from sklearn.utils.multiclass import type_of_target

# Re-export from submodules for backward compatibility
from lazypredict._base import (  # noqa: F401
    LazyEstimator,
    _exclude_estimators,
    _resolve_estimators,
    _validate_fit_inputs,
    _validate_init_params,
)
from lazypredict.config import (
    REMOVED_CLASSIFIERS,
    REMOVED_REGRESSORS,
    VALID_ENCODERS,
)
from lazypredict._timeout import time_limit  # noqa: F401  (backward compatibility)
from lazypredict.exceptions import TimeoutException  # noqa: F401
from lazypredict.foundation import TABFM_AVAILABLE, TabFMClassifier, TabFMRegressor
from lazypredict.integrations.mlflow import (  # noqa: F401
    MLFLOW_AVAILABLE,
    is_mlflow_tracking_enabled,
    setup_mlflow,
)
from lazypredict.metrics import adjusted_rsquared
from lazypredict.preprocessing import (  # noqa: F401
    CATEGORY_ENCODERS_AVAILABLE,
    build_preprocessor,
    categorical_transformer_high,
    categorical_transformer_low,
    get_card_split,
    get_categorical_encoder,
    numeric_transformer,
    prepare_dataframes,
)
from lazypredict._optional import warn_if_broken

# Module-level logger — users can configure via logging.getLogger("lazypredict")
logger = logging.getLogger("lazypredict")

# Keep private aliases used in the module
_VALID_ENCODERS = VALID_ENCODERS
_REMOVED_CLASSIFIERS = REMOVED_CLASSIFIERS
_REMOVED_REGRESSORS = REMOVED_REGRESSORS

# Private aliases for prepare/build used within fit()
_prepare_dataframes = prepare_dataframes
_build_preprocessor = build_preprocessor

# Optional xgboost
try:
    import xgboost
    _XGBOOST_AVAILABLE = True
except Exception as exc:  # missing, or installed but broken
    _XGBOOST_AVAILABLE = False
    warn_if_broken("xgboost", exc)

# Optional lightgbm
try:
    import lightgbm
    _LIGHTGBM_AVAILABLE = True
except Exception as exc:  # missing, or installed but broken
    _LIGHTGBM_AVAILABLE = False
    warn_if_broken("lightgbm", exc)

# Optional catboost
try:
    import catboost
    _CATBOOST_AVAILABLE = True
except Exception as exc:  # missing, or installed but broken
    _CATBOOST_AVAILABLE = False
    warn_if_broken("catboost", exc)

# Optional perpetual
try:
    from perpetual import PerpetualBooster
    PERPETUAL_AVAILABLE = True
except Exception as exc:  # missing, or installed but broken
    PERPETUAL_AVAILABLE = False
    warn_if_broken("perpetual", exc)

# PerpetualBooster itself is not a scikit-learn estimator and defaults to a
# classification objective; perpetual >= 1.0.35 has a wrapper for each task.
_PERPETUAL_CLASSIFIER: Any = None
_PERPETUAL_REGRESSOR: Any = None
if PERPETUAL_AVAILABLE:
    try:
        from perpetual.sklearn import PerpetualClassifier, PerpetualRegressor
        _PERPETUAL_CLASSIFIER, _PERPETUAL_REGRESSOR = PerpetualClassifier, PerpetualRegressor
    except ImportError:  # older perpetual
        _PERPETUAL_CLASSIFIER = _PERPETUAL_REGRESSOR = PerpetualBooster

# Optional InterpretML (EBM)
try:
    from interpret.glassbox import (
        ExplainableBoostingClassifier,
        ExplainableBoostingRegressor,
    )
    _INTERPRET_AVAILABLE = True
except Exception as exc:  # missing, or installed but broken
    _INTERPRET_AVAILABLE = False
    warn_if_broken("interpret", exc)

# Intel Extension for Scikit-learn: only report whether it is installed.
# Patching scikit-learn is the user's decision; doing it at import time
# changed every scikit-learn estimator in the user's process.
INTEL_EXTENSION_AVAILABLE = importlib.util.find_spec("sklearnex") is not None

# Optional MLflow
try:
    import mlflow
except Exception as exc:  # missing, or installed but broken
    mlflow = None  # type: ignore[assignment]
    warn_if_broken("mlflow", exc)

# Kept as module-level lists for backward compatibility but built fresh
CLASSIFIERS: List[Tuple[str, Any]] = [
    est
    for est in all_estimators()
    if issubclass(est[1], ClassifierMixin) and est[0] not in _REMOVED_CLASSIFIERS
]

REGRESSORS: List[Tuple[str, Any]] = [
    est
    for est in all_estimators()
    if issubclass(est[1], RegressorMixin) and est[0] not in _REMOVED_REGRESSORS
]

# Append optional boosting models
if _XGBOOST_AVAILABLE:
    REGRESSORS.append(("XGBRegressor", xgboost.XGBRegressor))
    CLASSIFIERS.append(("XGBClassifier", xgboost.XGBClassifier))

if _LIGHTGBM_AVAILABLE:
    REGRESSORS.append(("LGBMRegressor", lightgbm.LGBMRegressor))
    CLASSIFIERS.append(("LGBMClassifier", lightgbm.LGBMClassifier))

if _CATBOOST_AVAILABLE:
    REGRESSORS.append(("CatBoostRegressor", catboost.CatBoostRegressor))
    CLASSIFIERS.append(("CatBoostClassifier", catboost.CatBoostClassifier))

if PERPETUAL_AVAILABLE:
    REGRESSORS.append(("PerpetualBooster", _PERPETUAL_REGRESSOR))
    CLASSIFIERS.append(("PerpetualBooster", _PERPETUAL_CLASSIFIER))

if _INTERPRET_AVAILABLE:
    CLASSIFIERS.append(("ExplainableBoostingClassifier", ExplainableBoostingClassifier))
    REGRESSORS.append(("ExplainableBoostingRegressor", ExplainableBoostingRegressor))

# Selectable by name, but never part of "all": the pretrained weights are
# several GB and licensed for non-commercial use only.
OPT_IN_CLASSIFIERS: List[Tuple[str, Any]] = [("TabFM", TabFMClassifier)] if TABFM_AVAILABLE else []
OPT_IN_REGRESSORS: List[Tuple[str, Any]] = [("TabFM", TabFMRegressor)] if TABFM_AVAILABLE else []

# Backward-compatible aliases for removed_ lists
removed_classifiers = list(_REMOVED_CLASSIFIERS)
removed_regressors = list(_REMOVED_REGRESSORS)


def _use_perpetual_wrapper(
    estimators: List[Tuple[str, Any]], wrapper: Any
) -> List[Tuple[str, Any]]:
    """Replace a ``PerpetualBooster`` class passed by the user with *wrapper*."""
    if not PERPETUAL_AVAILABLE:
        return estimators
    return [(name, wrapper if cls is PerpetualBooster else cls) for name, cls in estimators]


def _weighted_ovr_roc_auc(y_true: Any, proba: np.ndarray, classes: np.ndarray) -> float:
    """Support-weighted one-vs-rest ROC AUC over the classes present in *y_true*.

    Same value as ``roc_auc_score(..., multi_class="ovr", average="weighted")``,
    but it stays defined when the test split lacks a class seen in training
    (that class has zero weight), on every supported scikit-learn version.
    """
    y_true = np.asarray(y_true)
    scores, weights = [], []
    for column, label in enumerate(classes):
        positive = y_true == label
        if positive.any() and not positive.all():
            scores.append(roc_auc_score(positive.astype(int), proba[:, column]))
            weights.append(positive.sum())
    if not scores:
        raise ValueError("ROC AUC needs at least two classes in y_true")
    return float(np.average(scores, weights=weights))


# ---------------------------------------------------------------------------
# LazyClassifier
# ---------------------------------------------------------------------------


class LazyClassifier(LazyEstimator):
    """Fit all classification algorithms available in scikit-learn and benchmark them.

    Parameters
    ----------
    verbose : int, optional (default=0)
        Set to a positive number to enable progress bars and per-model metric output.
    ignore_warnings : bool, optional (default=True)
        When True, warnings and errors from individual models are suppressed.
    custom_metric : callable, list of callables or None, optional (default=None)
        Functions ``f(y_true, y_pred)`` used for additional evaluation. With
        ``cv``, their mean and standard deviation over the folds are added.
    predictions : bool, optional (default=False)
        When True, ``fit()`` returns a tuple of (scores, predictions_dataframe).
    random_state : int, optional (default=42)
        Random seed passed to models that accept it.
    classifiers : list, str or ``"all"``, optional (default="all")
        ``"all"`` for every available classifier, or a list of model names,
        categories and estimator classes to train. Categories are scikit-learn
        modules such as ``"linear_model"``, ``"tree"`` or ``"svm"``, and
        ``"boosting"``. Unknown names raise a ``ValueError``.
    cv : int or None, optional (default=None)
        Number of folds for cross-validation.  If None, uses train/test split only.
    timeout : int or float or None, optional (default=None)
        Maximum training time in seconds for each model. On POSIX systems,
        when ``fit()`` runs in the main thread, training is interrupted once
        the limit is reached (code inside C extensions is interrupted when it
        returns to Python); elsewhere the model is discarded after it
        finishes. Timed-out models are listed in ``errors`` as
        ``TimeoutException``.
    categorical_encoder : str, optional (default='onehot')
        Encoder for categorical features: ``'onehot'``, ``'ordinal'``,
        ``'target'``, or ``'binary'``.
    n_jobs : int, optional (default=-1)
        Number of parallel jobs for cross-validation. -1 uses all processors.
    max_models : int or None, optional (default=None)
        Maximum number of models to train. None means train all.
    progress_callback : callable or None, optional (default=None)
        Callback ``f(model_name, current, total, metrics)`` called after each model.
    use_gpu : bool, optional (default=False)
        When True, enables GPU acceleration.
    tune : bool, optional (default=False)
        When True, tunes the top-k models after initial benchmarking.
    tune_top_k : int, optional (default=5)
        Number of top models to tune.
    tune_trials : int, optional (default=50)
        Number of optimization trials per model.
    tune_timeout : int, float, or None, optional (default=None)
        Maximum seconds per model tuning.
    tune_backend : str, optional (default='optuna')
        Tuning backend: ``'optuna'``, ``'sklearn'``, or ``'flaml'``.
    exclude_classifiers : str, type, list or None, optional (default=None)
        Models to leave out: a name, category or class, or a list of them.
        Unknown names raise a ``ValueError``.
    tune_rank_by : str or None, optional (default=None)
        Score column that decides which ``tune_top_k`` models are tuned, e.g.
        ``"ROC AUC"`` or ``"F1 Score CV Mean"`` (``CV Mean`` columns need ``cv``), or the
        name of a ``custom_metric``. Lower is better for RMSE and for metrics
        named ``*_error``, ``*_loss`` or ``*_deviance``, higher otherwise.
        None uses ``"Balanced Accuracy"``.
    tune_metric : str, callable or None, optional (default=None)
        What tuning maximises: a scikit-learn scorer name such as
        ``"roc_auc"``, or a scorer from ``make_scorer``.
        None uses ``"balanced_accuracy"``.

    Examples
    --------
    >>> from lazypredict.Supervised import LazyClassifier
    >>> from sklearn.datasets import load_breast_cancer
    >>> from sklearn.model_selection import train_test_split
    >>> data = load_breast_cancer()
    >>> X = data.data
    >>> y = data.target
    >>> X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.5, random_state=123)
    >>> clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
    >>> models, predictions = clf.fit(X_train, X_test, y_train, y_test)
    """

    _comparison_metric = "Balanced Accuracy"

    def __init__(
        self,
        verbose: int = 0,
        ignore_warnings: bool = True,
        custom_metric: Union[None, Callable, Sequence[Callable]] = None,
        predictions: bool = False,
        random_state: int = 42,
        classifiers: Union[str, List] = "all",
        cv: Optional[int] = None,
        timeout: Optional[Union[int, float]] = None,
        categorical_encoder: str = "onehot",
        n_jobs: int = -1,
        max_models: Optional[int] = None,
        progress_callback: Optional[Callable] = None,
        use_gpu: bool = False,
        tune: bool = False,
        tune_top_k: int = 5,
        tune_trials: int = 50,
        tune_timeout: Optional[Union[int, float]] = None,
        tune_backend: str = "optuna",
        exclude_classifiers: Union[None, str, type, List] = None,
        tune_rank_by: Optional[str] = None,
        tune_metric: Union[None, str, Callable] = None,
    ):
        super().__init__(
            verbose=verbose,
            ignore_warnings=ignore_warnings,
            custom_metric=custom_metric,
            predictions=predictions,
            random_state=random_state,
            cv=cv,
            timeout=timeout,
            categorical_encoder=categorical_encoder,
            n_jobs=n_jobs,
            max_models=max_models,
            progress_callback=progress_callback,
            use_gpu=use_gpu,
            tune=tune,
            tune_top_k=tune_top_k,
            tune_trials=tune_trials,
            tune_timeout=tune_timeout,
            tune_backend=tune_backend,
            tune_rank_by=tune_rank_by,
            tune_metric=tune_metric,
        )
        self.classifiers = classifiers
        self.exclude_classifiers = exclude_classifiers

    def _estimator_step_name(self) -> str:
        return "classifier"

    def _validate_target(self, y_train: Any) -> None:
        target_type = type_of_target(y_train)
        if target_type.startswith("continuous"):
            raise ValueError(
                "LazyClassifier needs class labels, but y_train looks like a "
                f"continuous target (type_of_target: {target_type!r}). "
                "Use LazyRegressor for regression problems."
            )
        if target_type == "multiclass":
            n_samples = len(y_train)
            n_classes = len(np.unique(np.asarray(y_train)))
            if n_classes > 20 and n_classes > 0.5 * n_samples:
                warnings.warn(
                    f"y_train has {n_classes} distinct labels for {n_samples} samples, "
                    "so most classes have a single example. If this is a numeric "
                    "regression target, use LazyRegressor instead.",
                    UserWarning,
                    stacklevel=3,
                )

    def _get_estimator_list(self) -> List[Tuple[str, Any]]:
        available = CLASSIFIERS if self.classifiers == "all" else CLASSIFIERS + OPT_IN_CLASSIFIERS
        return _use_perpetual_wrapper(
            _resolve_estimators(self.classifiers, available, "classifier"), _PERPETUAL_CLASSIFIER
        )

    def _exclude(self, estimators: List[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
        return _exclude_estimators(
            estimators, self.exclude_classifiers, CLASSIFIERS + OPT_IN_CLASSIFIERS, "classifier"
        )

    def _metric_columns(self) -> List[str]:
        return ["Accuracy", "Balanced Accuracy", "ROC AUC", "F1 Score", "Precision", "Recall"]

    def _fold_scores(self, cv_results: Dict[str, Any]) -> Dict[str, np.ndarray]:
        keys = {
            "Accuracy": "test_accuracy",
            "Balanced Accuracy": "test_balanced_accuracy",
            "ROC AUC": "test_roc_auc",
            "F1 Score": "test_f1_weighted",
            "Precision": "test_precision_weighted",
            "Recall": "test_recall_weighted",
        }
        return {name: cv_results[key] for name, key in keys.items() if key in cv_results}

    def predict_proba(
        self,
        X_test: Union[pd.DataFrame, np.ndarray],
        model_name: Optional[str] = None,
        tuned: bool = False,
    ) -> Union[Dict[str, pd.DataFrame], pd.DataFrame]:
        """Predict class probabilities using fitted models.

        Parameters
        ----------
        X_test : array-like
            Test feature matrix (NumPy input gets the training column names).
        model_name : str or None, optional (default=None)
            Specific model to use. If None, returns the probabilities of every
            model that provides them.
        tuned : bool, optional (default=False)
            Use the tuned models (``tuned_models_``) instead.

        Returns
        -------
        pandas.DataFrame or dict
            One column per class and the index of ``X_test``, or a dictionary
            of such frames keyed by model name.
        """
        models = self._models_for(tuned, "No models have been fitted yet. Please call fit() first.")
        X_test = self._to_frame(X_test)
        if model_name is None:
            models = {name: model for name, model in models.items() if hasattr(model, "predict_proba")}
        elif model_name not in models:
            raise ValueError(
                f"Model '{model_name}' not found. Available models: {list(models.keys())}"
            )
        elif not hasattr(models[model_name], "predict_proba"):
            raise ValueError(f"{model_name} does not provide class probabilities.")
        else:
            models = {model_name: models[model_name]}
        probabilities = {
            name: pd.DataFrame(
                model.predict_proba(X_test), index=X_test.index, columns=model.classes_
            )
            for name, model in models.items()
        }
        return probabilities if model_name is None else probabilities[model_name]

    def _tune_scoring(self) -> str:
        return "balanced_accuracy"

    def _cv_scoring(self, y_train: Any, pipe: Pipeline) -> Optional[Dict[str, str]]:
        scoring = {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_weighted": "f1_weighted",
            "precision_weighted": "precision_weighted",
            "recall_weighted": "recall_weighted",
        }
        # Only request ROC AUC when the model can produce scores for it:
        # scikit-learn checks every scorer's response method up front, so an
        # unsupported one would abort the whole cross-validation. Binary
        # "roc_auc" accepts decision_function like the test-set ROC AUC; the
        # multiclass variant needs probabilities.
        if type_of_target(y_train) == "binary":
            if hasattr(pipe, "predict_proba") or hasattr(pipe, "decision_function"):
                scoring["roc_auc"] = "roc_auc"
        elif hasattr(pipe, "predict_proba"):
            scoring["roc_auc"] = "roc_auc_ovr_weighted"
        return scoring

    def _cv_column_names(self) -> List[str]:
        return [
            "Accuracy CV Mean", "Accuracy CV Std",
            "Balanced Accuracy CV Mean", "Balanced Accuracy CV Std",
            "ROC AUC CV Mean", "ROC AUC CV Std",
            "F1 Score CV Mean", "F1 Score CV Std",
            "Precision CV Mean", "Precision CV Std",
            "Recall CV Mean", "Recall CV Std",
        ] + self._custom_cv_column_names()

    def _process_cv_results(
        self, cv_results: Dict[str, Any], X_train: pd.DataFrame
    ) -> Dict[str, Optional[float]]:
        result: Dict[str, Optional[float]] = {
            "Accuracy CV Mean": cv_results["test_accuracy"].mean(),
            "Accuracy CV Std": cv_results["test_accuracy"].std(),
            "Balanced Accuracy CV Mean": cv_results["test_balanced_accuracy"].mean(),
            "Balanced Accuracy CV Std": cv_results["test_balanced_accuracy"].std(),
            "F1 Score CV Mean": cv_results["test_f1_weighted"].mean(),
            "F1 Score CV Std": cv_results["test_f1_weighted"].std(),
            "Precision CV Mean": cv_results["test_precision_weighted"].mean(),
            "Precision CV Std": cv_results["test_precision_weighted"].std(),
            "Recall CV Mean": cv_results["test_recall_weighted"].mean(),
            "Recall CV Std": cv_results["test_recall_weighted"].std(),
        }
        roc_auc = cv_results.get("test_roc_auc")
        result["ROC AUC CV Mean"] = np.nan if roc_auc is None else roc_auc.mean()
        result["ROC AUC CV Std"] = np.nan if roc_auc is None else roc_auc.std()
        return result

    def _compute_metrics(
        self, pipe: Pipeline, X_test: pd.DataFrame, y_test: Any, X_train: pd.DataFrame
    ) -> Dict[str, Any]:
        y_pred = pipe.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred, normalize=True)
        b_accuracy = balanced_accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall_val = recall_score(y_test, y_pred, average="weighted")

        roc_auc = np.nan
        try:
            if hasattr(pipe, "predict_proba"):
                y_pred_proba = pipe.predict_proba(X_test)
                if y_pred_proba.shape[1] == 2:
                    roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
                else:
                    roc_auc = _weighted_ovr_roc_auc(y_test, y_pred_proba, pipe.classes_)
            elif hasattr(pipe, "decision_function"):
                roc_auc = roc_auc_score(y_test, pipe.decision_function(X_test))
            else:
                roc_auc = roc_auc_score(y_test, y_pred)
        except Exception as roc_exc:
            if not self.ignore_warnings:
                logger.warning(
                    "ROC AUC couldn't be calculated for %s: %s",
                    type(pipe.steps[-1][1]).__name__, roc_exc,
                )

        return {
            "accuracy": accuracy,
            "balanced_accuracy": b_accuracy,
            "roc_auc": roc_auc,
            "f1": f1,
            "precision": precision,
            "recall": recall_val,
        }

    def _build_scores_dataframe(self, results: List[Dict[str, Any]]) -> pd.DataFrame:
        if not results:
            return pd.DataFrame()

        rows = []
        for r in results:
            row: Dict[str, Any] = {
                "Model": r["name"],
                "Accuracy": r["accuracy"],
                "Balanced Accuracy": r["balanced_accuracy"],
                "ROC AUC": r["roc_auc"],
                "F1 Score": r["f1"],
                "Precision": r["precision"],
                "Recall": r["recall"],
            }
            row.update(self._custom_metric_columns(r))
            # CV columns
            for col in self._cv_column_names():
                if col in r:
                    row[col] = r[col]
            row["Time Taken"] = r["time"]
            rows.append(row)

        scores = pd.DataFrame(rows)
        scores = scores.sort_values(by="Balanced Accuracy", ascending=False).set_index("Model")
        return scores

    def _log_verbose(self, name: str, metrics: Dict[str, Any]) -> None:
        logger.info(
            "Model=%s Accuracy=%.4f BalAcc=%.4f ROC_AUC=%s F1=%.4f Time=%.2fs",
            name,
            metrics["accuracy"],
            metrics["balanced_accuracy"],
            metrics["roc_auc"],
            metrics["f1"],
            metrics["time"],
        )


# ---------------------------------------------------------------------------
# LazyRegressor
# ---------------------------------------------------------------------------


class LazyRegressor(LazyEstimator):
    """Fit all regression algorithms available in scikit-learn and benchmark them.

    Parameters
    ----------
    verbose : int, optional (default=0)
        Set to a positive number to enable progress bars and per-model metric output.
    ignore_warnings : bool, optional (default=True)
        When True, warnings and errors from individual models are suppressed.
    custom_metric : callable, list of callables or None, optional (default=None)
        Functions ``f(y_true, y_pred)`` used for additional evaluation. With
        ``cv``, their mean and standard deviation over the folds are added.
    predictions : bool, optional (default=False)
        When True, ``fit()`` returns a tuple of (scores, predictions_dataframe).
    random_state : int, optional (default=42)
        Random seed passed to models that accept it.
    regressors : list, str or ``"all"``, optional (default="all")
        ``"all"`` for every available regressor, or a list of model names,
        categories and estimator classes to train. Categories are scikit-learn
        modules such as ``"linear_model"``, ``"tree"`` or ``"svm"``, and
        ``"boosting"``. Unknown names raise a ``ValueError``.
    cv : int or None, optional (default=None)
        Number of folds for cross-validation.  If None, uses train/test split only.
    timeout : int or float or None, optional (default=None)
        Maximum training time in seconds for each model. On POSIX systems,
        when ``fit()`` runs in the main thread, training is interrupted once
        the limit is reached (code inside C extensions is interrupted when it
        returns to Python); elsewhere the model is discarded after it
        finishes. Timed-out models are listed in ``errors`` as
        ``TimeoutException``.
    categorical_encoder : str, optional (default='onehot')
        Encoder for categorical features: ``'onehot'``, ``'ordinal'``,
        ``'target'``, or ``'binary'``.
    n_jobs : int, optional (default=-1)
        Number of parallel jobs for cross-validation. -1 uses all processors.
    max_models : int or None, optional (default=None)
        Maximum number of models to train. None means train all.
    progress_callback : callable or None, optional (default=None)
        Callback ``f(model_name, current, total, metrics)`` called after each model.
    use_gpu : bool, optional (default=False)
        When True, enables GPU acceleration. Falls back to CPU if CUDA is unavailable.
    tune : bool, optional (default=False)
        When True, tunes the top-k models after initial benchmarking.
    tune_top_k : int, optional (default=5)
        Number of top models to tune.
    tune_trials : int, optional (default=50)
        Number of optimization trials per model.
    tune_timeout : int, float, or None, optional (default=None)
        Maximum seconds per model tuning.
    tune_backend : str, optional (default='optuna')
        Tuning backend: ``'optuna'``, ``'sklearn'``, or ``'flaml'``.
    exclude_regressors : str, type, list or None, optional (default=None)
        Models to leave out: a name, category or class, or a list of them.
        Unknown names raise a ``ValueError``.
    tune_rank_by : str or None, optional (default=None)
        Score column that decides which ``tune_top_k`` models are tuned, e.g.
        ``"RMSE"`` or ``"R-Squared CV Mean"`` (``CV Mean`` columns need ``cv``), or the
        name of a ``custom_metric``. Lower is better for RMSE and for metrics
        named ``*_error``, ``*_loss`` or ``*_deviance``, higher otherwise.
        None uses ``"Adjusted R-Squared"``.
    tune_metric : str, callable or None, optional (default=None)
        What tuning maximises: a scikit-learn scorer name such as
        ``"neg_mean_absolute_error"``, or a scorer from ``make_scorer``.
        None uses ``"r2"``.

    Examples
    --------
    >>> from lazypredict.Supervised import LazyRegressor
    >>> from sklearn import datasets
    >>> from sklearn.utils import shuffle
    >>> import numpy as np
    >>> diabetes = datasets.load_diabetes()
    >>> X, y = shuffle(diabetes.data, diabetes.target, random_state=13)
    >>> X = X.astype(np.float32)
    >>> offset = int(X.shape[0] * 0.9)
    >>> X_train, y_train = X[:offset], y[:offset]
    >>> X_test, y_test = X[offset:], y[offset:]
    >>> reg = LazyRegressor(verbose=0, ignore_warnings=False, custom_metric=None)
    >>> models, predictions = reg.fit(X_train, X_test, y_train, y_test)
    """

    _comparison_metric = "R-Squared"

    def __init__(
        self,
        verbose: int = 0,
        ignore_warnings: bool = True,
        custom_metric: Union[None, Callable, Sequence[Callable]] = None,
        predictions: bool = False,
        random_state: int = 42,
        regressors: Union[str, List] = "all",
        cv: Optional[int] = None,
        timeout: Optional[Union[int, float]] = None,
        categorical_encoder: str = "onehot",
        n_jobs: int = -1,
        max_models: Optional[int] = None,
        progress_callback: Optional[Callable] = None,
        use_gpu: bool = False,
        tune: bool = False,
        tune_top_k: int = 5,
        tune_trials: int = 50,
        tune_timeout: Optional[Union[int, float]] = None,
        tune_backend: str = "optuna",
        exclude_regressors: Union[None, str, type, List] = None,
        tune_rank_by: Optional[str] = None,
        tune_metric: Union[None, str, Callable] = None,
    ):
        super().__init__(
            verbose=verbose,
            ignore_warnings=ignore_warnings,
            custom_metric=custom_metric,
            predictions=predictions,
            random_state=random_state,
            cv=cv,
            timeout=timeout,
            categorical_encoder=categorical_encoder,
            n_jobs=n_jobs,
            max_models=max_models,
            progress_callback=progress_callback,
            use_gpu=use_gpu,
            tune=tune,
            tune_top_k=tune_top_k,
            tune_trials=tune_trials,
            tune_timeout=tune_timeout,
            tune_backend=tune_backend,
            tune_rank_by=tune_rank_by,
            tune_metric=tune_metric,
        )
        self.regressors = regressors
        self.exclude_regressors = exclude_regressors

    def _estimator_step_name(self) -> str:
        return "regressor"

    def _get_estimator_list(self) -> List[Tuple[str, Any]]:
        available = REGRESSORS if self.regressors == "all" else REGRESSORS + OPT_IN_REGRESSORS
        return _use_perpetual_wrapper(
            _resolve_estimators(self.regressors, available, "regressor"), _PERPETUAL_REGRESSOR
        )

    def _exclude(self, estimators: List[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
        return _exclude_estimators(
            estimators, self.exclude_regressors, REGRESSORS + OPT_IN_REGRESSORS, "regressor"
        )

    def _metric_columns(self) -> List[str]:
        return ["Adjusted R-Squared", "R-Squared", "RMSE"]

    def _fold_scores(self, cv_results: Dict[str, Any]) -> Dict[str, np.ndarray]:
        return {
            "R-Squared": cv_results["test_r2"],
            "RMSE": np.sqrt(-cv_results["test_neg_mean_squared_error"]),
        }

    def _tune_scoring(self) -> str:
        return "r2"

    def _cv_scoring(self, y_train: Any, pipe: Pipeline) -> Optional[Dict[str, str]]:
        return {
            "r2": "r2",
            "neg_mean_squared_error": "neg_mean_squared_error",
        }

    def _cv_column_names(self) -> List[str]:
        return [
            "R-Squared CV Mean", "R-Squared CV Std",
            "Adjusted R-Squared CV Mean", "Adjusted R-Squared CV Std",
            "RMSE CV Mean", "RMSE CV Std",
        ] + self._custom_cv_column_names()

    def _process_cv_results(
        self, cv_results: Dict[str, Any], X_train: pd.DataFrame
    ) -> Dict[str, Optional[float]]:
        rmse_cv = np.sqrt(-cv_results["test_neg_mean_squared_error"])
        fold_size, remainder = divmod(X_train.shape[0], self.cv)
        # KFold gives the first remainder validation folds one extra observation.
        adj_r2_cv = [
            adjusted_rsquared(r2, fold_size + (fold < remainder), X_train.shape[1])
            for fold, r2 in enumerate(cv_results["test_r2"])
        ]
        return {
            "R-Squared CV Mean": cv_results["test_r2"].mean(),
            "R-Squared CV Std": cv_results["test_r2"].std(),
            "Adjusted R-Squared CV Mean": np.mean(adj_r2_cv),
            "Adjusted R-Squared CV Std": np.std(adj_r2_cv),
            "RMSE CV Mean": rmse_cv.mean(),
            "RMSE CV Std": rmse_cv.std(),
        }

    def _compute_metrics(
        self, pipe: Pipeline, X_test: pd.DataFrame, y_test: Any, X_train: pd.DataFrame
    ) -> Dict[str, Any]:
        y_pred = pipe.predict(X_test)
        r_squared = r2_score(y_test, y_pred)
        adj_rsquared = adjusted_rsquared(
            r_squared, X_test.shape[0], X_test.shape[1]
        )
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        return {
            "r_squared": r_squared,
            "adjusted_r_squared": adj_rsquared,
            "rmse": rmse,
        }

    def _build_scores_dataframe(self, results: List[Dict[str, Any]]) -> pd.DataFrame:
        if not results:
            return pd.DataFrame()

        rows = []
        for r in results:
            row: Dict[str, Any] = {
                "Model": r["name"],
                "Adjusted R-Squared": r["adjusted_r_squared"],
                "R-Squared": r["r_squared"],
                "RMSE": r["rmse"],
            }
            # CV columns
            for col in self._cv_column_names():
                if col in r:
                    row[col] = r[col]
            row.update(self._custom_metric_columns(r))
            row["Time Taken"] = r["time"]
            rows.append(row)

        scores = pd.DataFrame(rows)
        # Adjusted R² is NaN when the test set has no more rows than features;
        # R² then decides the order.
        scores = scores.sort_values(
            by=["Adjusted R-Squared", "R-Squared"], ascending=False, na_position="last"
        ).set_index("Model")
        return scores

    def _log_verbose(self, name: str, metrics: Dict[str, Any]) -> None:
        logger.info(
            "Model=%s R2=%.4f AdjR2=%.4f RMSE=%.4f Time=%.2fs",
            name,
            metrics["r_squared"],
            metrics["adjusted_r_squared"],
            metrics["rmse"],
            metrics["time"],
        )


# Backward-compatible aliases
Regression = LazyRegressor
Classification = LazyClassifier
