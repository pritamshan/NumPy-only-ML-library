"""Binary logistic regression trained with full-batch gradient descent."""

from __future__ import annotations

from typing import Self

import numpy as np


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Evaluate σ(z) piecewise without passing large values to exp."""
    positive_exp = np.exp(-np.maximum(logits, 0.0))
    negative_exp = np.exp(np.minimum(logits, 0.0))
    return np.where(
        logits >= 0.0,
        1.0 / (1.0 + positive_exp),
        negative_exp / (1.0 + negative_exp),
    )


def _validate_xy(
    features: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return validated float64 features and binary targets."""
    design = np.asarray(features, dtype=np.float64)
    response = np.asarray(targets, dtype=np.float64)
    if design.ndim != 2 or response.ndim != 1:
        raise ValueError("X must be 2D and y must be 1D")
    if design.shape[0] != response.shape[0] or design.shape[0] == 0:
        raise ValueError("X and y must have the same non-zero sample count")
    if not np.all(np.isin(response, (0.0, 1.0))):
        raise ValueError("y must contain binary labels 0 and 1")
    return design, response


class LogisticRegression:
    """Minimise binary log-loss with optional L2-penalised weights."""

    def __init__(
        self,
        lr: float = 0.1,
        n_iters: int = 2_000,
        l2: float = 0.0,
        fit_intercept: bool = True,
    ) -> None:
        """Configure full-batch gradient descent and L2 strength."""
        if lr <= 0.0 or n_iters < 1 or l2 < 0.0:
            raise ValueError("lr and n_iters must be positive; l2 cannot be negative")
        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.fit_intercept = fit_intercept

    def _design(self, features: np.ndarray) -> np.ndarray:
        """Prepend ones so the intercept participates in the affine map."""
        if not self.fit_intercept:
            return features
        return np.column_stack((np.ones(features.shape[0]), features))

    def _gradient_descent(
        self,
        design: np.ndarray,
        targets: np.ndarray,
    ) -> np.ndarray:
        """Apply Xᵀ(σ(Xw)-y)/n, excluding the intercept from L2."""
        weights = np.zeros(design.shape[1], dtype=np.float64)
        self.loss_history_: list[float] = []
        for _ in range(self.n_iters):
            probabilities = _sigmoid(design @ weights)
            clipped = np.clip(probabilities, 1e-15, 1.0 - 1e-15)
            data_loss = -np.mean(
                targets * np.log(clipped)
                + (1.0 - targets) * np.log(1.0 - clipped)
            )
            penalised = weights[int(self.fit_intercept) :]
            penalty = 0.5 * self.l2 * (penalised @ penalised)
            self.loss_history_.append(float(data_loss + penalty))
            gradient = design.T @ (probabilities - targets) / len(targets)
            gradient[int(self.fit_intercept) :] += self.l2 * penalised
            weights -= self.lr * gradient
        return weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Estimate binary log-odds coefficients and return this estimator."""
        features, targets = _validate_xy(X, y)
        weights = self._gradient_descent(self._design(features), targets)
        offset = int(self.fit_intercept)
        self.intercept_ = float(weights[0]) if self.fit_intercept else 0.0
        self.coef_ = weights[offset:].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities in sklearn-compatible [1-p, p] columns."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict_proba")
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.coef_.shape[0]:
            raise ValueError("X has an incompatible shape")
        positive = _sigmoid(features @ self.coef_ + self.intercept_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class one when its estimated probability is at least 0.5."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
