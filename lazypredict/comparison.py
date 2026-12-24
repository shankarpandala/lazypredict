"""Statistical comparison of models scored on the same cross-validation folds."""

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


def _holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values; NaN entries are ignored."""
    adjusted = np.full(len(p_values), np.nan)
    order = [i for i in np.argsort(p_values) if not np.isnan(p_values[i])]
    largest = 0.0
    for rank, i in enumerate(order):
        largest = max(largest, min(1.0, (len(order) - rank) * p_values[i]))
        adjusted[i] = largest
    return adjusted


def corrected_paired_ttest(scores: np.ndarray, baseline: np.ndarray) -> float:
    """Two-sided p-value of the corrected paired t-test for k-fold CV scores.

    The training sets of k-fold cross-validation overlap, so an ordinary paired
    t-test finds too many differences. Nadeau and Bengio (2003) increase the
    variance by the ratio of test to training size, ``1 / (k - 1)`` here.
    """
    differences = np.asarray(scores, dtype=float) - np.asarray(baseline, dtype=float)
    k = len(differences)
    if k < 2 or np.isnan(differences).any():
        return float("nan")
    # The t-statistic is scale invariant. Normalize before squaring so that
    # small score units do not turn a nonzero variance into zero.
    scale = np.max(np.abs(differences))
    if scale == 0:
        return 1.0
    differences /= scale
    mean, variance = differences.mean(), differences.var(ddof=1)
    if variance == 0:
        return 0.0
    t = mean / np.sqrt((1 / k + 1 / (k - 1)) * variance)
    return float(2 * stats.t.sf(abs(t), df=k - 1))


def compare_fold_scores(fold_scores: Dict[str, np.ndarray], baseline: str) -> pd.DataFrame:
    """Compare every model with *baseline* on their per-fold scores."""
    reference = fold_scores[baseline]
    names = [name for name in fold_scores if name != baseline]
    p_values = np.array([corrected_paired_ttest(fold_scores[name], reference) for name in names])
    return pd.DataFrame(
        {
            "Mean": [np.mean(fold_scores[name]) for name in names],
            "Difference": [np.mean(fold_scores[name] - reference) for name in names],
            "p-value": p_values,
            "Adjusted p-value": _holm(p_values),
        },
        index=pd.Index(names, name="Model"),
        dtype=float,
    )
