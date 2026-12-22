"""Pretrained tabular foundation models (optional).

TabFM is used through the ``tabfm`` package. Its code is Apache-2.0, but its
pretrained weights are licensed for non-commercial, non-production use only
and take several GB. It is therefore never part of ``"all"``: it only runs
when it is selected by name, e.g. ``LazyClassifier(classifiers=["TabFM"])``.
"""

import copy
import importlib.util
import logging
from typing import Any, Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger("lazypredict")

TABFM_AVAILABLE = importlib.util.find_spec("tabfm") is not None


class _TabFMBase(BaseEstimator):
    """Loads the pretrained model in ``fit()``, so no constructor argument is required.

    Parameters
    ----------
    n_estimators : int, optional (default=32)
        Ensemble members; fewer are faster.
    backend : str or None, optional (default=None)
        ``"pytorch"`` or ``"jax"``. None uses PyTorch when it is installed.
    checkpoint_path : str or None, optional (default=None)
        Local weights. None downloads them from Hugging Face on first use.
    device : str or None, optional (default=None)
        PyTorch device, e.g. ``"cuda"``.
    random_state : int, optional (default=42)
        Seed of the ensemble.
    """

    _task = ""
    _estimator_name = ""
    # Each cross-validation worker process would load its own copy of the weights.
    _serial_cv = True
    _license_notice_shown = False

    def __init__(
        self,
        n_estimators: int = 32,
        backend: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.backend = backend
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.random_state = random_state

    def _load_model(self) -> Any:
        """The pretrained network (cached by tabfm for the whole process)."""
        import tabfm

        if self.backend not in (None, "pytorch", "jax"):
            raise ValueError(f"backend must be 'pytorch', 'jax' or None, got {self.backend!r}")
        for backend in [self.backend] if self.backend else ["pytorch", "jax"]:
            module = getattr(tabfm, f"tabfm_v1_0_0_{backend}", None)
            if module is not None:
                break
        else:
            raise ImportError(
                f"tabfm has no usable {self.backend or 'PyTorch or JAX'} backend. "
                "Install with: pip install lazypredict[tabfm]"
            )
        if self.checkpoint_path is None and not _TabFMBase._license_notice_shown:
            _TabFMBase._license_notice_shown = True
            logger.warning(
                "TabFM uses pretrained weights licensed for non-commercial, non-production "
                "use only (tabfm-non-commercial-v1.0); several GB are downloaded on first use."
            )
        kwargs: Dict[str, Any] = {}
        if self.device is not None and backend == "pytorch":
            kwargs["device"] = self.device
        return module.load(self._task, self.checkpoint_path, **kwargs)

    def fit(self, X: Any, y: Any) -> Any:
        """Store the training data as context; the network itself is not trained."""
        import tabfm

        estimator_class = getattr(tabfm, self._estimator_name)
        self.estimator_ = estimator_class(
            model=self._load_model(),
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        self.estimator_.fit(X, np.asarray(y))
        self.n_features_in_ = np.shape(X)[1]
        return self

    def _fitted(self) -> Any:
        check_is_fitted(self, "estimator_")
        if self.estimator_.model is None:  # unpickled
            self.estimator_.model = self._load_model()
        return self.estimator_

    def predict(self, X: Any) -> np.ndarray:
        """Predict with the training data as context."""
        return np.asarray(self._fitted().predict(X))

    def __getstate__(self) -> Dict[str, Any]:
        # The weights are not saved: they are large, and licensed separately.
        state = dict(super().__getstate__())
        if "estimator_" in state:
            state["estimator_"] = copy.copy(state["estimator_"])
            state["estimator_"].model = None
        return state


class TabFMClassifier(ClassifierMixin, _TabFMBase):
    """Google TabFM classifier; see :class:`_TabFMBase` for the parameters."""

    _task = "classification"
    _estimator_name = "TabFMClassifier"

    def fit(self, X: Any, y: Any) -> Any:
        super().fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities, in the order of ``classes_``."""
        return np.asarray(self._fitted().predict_proba(X))


class TabFMRegressor(RegressorMixin, _TabFMBase):
    """Google TabFM regressor; see :class:`_TabFMBase` for the parameters."""

    _task = "regression"
    _estimator_name = "TabFMRegressor"
