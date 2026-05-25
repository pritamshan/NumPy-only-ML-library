"""Common supervised-learning metrics implemented directly with NumPy."""

from __future__ import annotations

import numpy as np


def _paired(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return equally shaped, non-empty one-dimensional arrays."""
    left = np.asarray(first).ravel()
    right = np.asarray(second).ravel()
    if left.shape != right.shape or left.size == 0:
        raise ValueError("inputs must be non-empty and have matching shapes")
    return left, right


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the fraction 1/n * sum(I[y_i equals prediction_i])."""
    truth, predictions = _paired(y_true, y_pred)
    return float(np.mean(truth == predictions))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return mean squared error 1/n * sum((y_i - prediction_i)²)."""
    truth, predictions = _paired(y_true, y_pred)
    return float(np.mean((truth - predictions) ** 2))


def log_loss(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Return mean binary cross-entropy after clipping probabilities by eps."""
    truth = np.asarray(y_true, dtype=np.float64).ravel()
    probabilities = np.asarray(y_proba, dtype=np.float64)
    positive = probabilities[:, 1] if probabilities.ndim == 2 else probabilities.ravel()
    truth, positive = _paired(truth, positive)
    clipped = np.clip(positive, eps, 1.0 - eps)
    losses = truth * np.log(clipped) + (1.0 - truth) * np.log(1.0 - clipped)
    return float(-np.mean(losses))


def roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Return P(a random positive outscores a negative), with ties worth half."""
    truth, scores = _paired(y_true, y_scores)
    if not np.all(np.isin(truth, (0, 1))):
        raise ValueError("y_true must contain only binary labels 0 and 1")
    positives = truth == 1
    n_positive = int(positives.sum())
    n_negative = len(truth) - n_positive
    if n_positive == 0 or n_negative == 0:
        raise ValueError("roc_auc requires both classes")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    rank_ends = np.cumsum(counts)
    rank_starts = rank_ends - counts + 1
    average_ranks = (rank_starts + rank_ends) / 2.0
    positive_rank_sum = float(average_ranks[inverse][positives].sum())
    baseline = n_positive * (n_positive + 1) / 2.0
    return (positive_rank_sum - baseline) / (n_positive * n_negative)
