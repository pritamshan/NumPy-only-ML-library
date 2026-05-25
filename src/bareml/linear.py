"""Linear regression solved analytically or by full-batch optimisation."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np


def _validate_xy(
    features: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return validated float64 design and target arrays."""
    design = np.asarray(features, dtype=np.float64)
    response = np.asarray(targets, dtype=np.float64)
    if design.ndim != 2 or response.ndim != 1:
        raise ValueError("X must be 2D and y must be 1D")
    if design.shape[0] != response.shape[0] or design.shape[0] == 0:
        raise ValueError("X and y must contain the same non-zero sample count")
    return design, response


class LinearRegression:
    """Fit ordinary least squares with a normal equation or batch GD."""

    def __init__(
        self,
        solver: Literal["closed_form", "gd"] = "closed_form",
        fit_intercept: bool = True,
        lr: float = 0.05,
        n_iters: int = 2_000,
    ) -> None:
        """Configure the solver and full-batch gradient-descent controls."""
        if solver not in {"closed_form", "gd"}:
            raise ValueError(f"unsupported solver: {solver}")
        if lr <= 0.0 or n_iters < 1:
            raise ValueError("lr and n_iters must be positive")
        self.solver = solver
        self.fit_intercept = fit_intercept
        self.lr = lr
        self.n_iters = n_iters

    def _design(self, features: np.ndarray) -> np.ndarray:
        """Prepend the intercept column when intercept fitting is enabled."""
        if not self.fit_intercept:
            return features
        return np.column_stack((np.ones(features.shape[0]), features))

    def _closed_form(self, design: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Solve (XᵀX)w=Xᵀy; solve is stabler and cheaper than an inverse."""
        gram = design.T @ design
        return np.linalg.solve(gram, design.T @ targets)

    def _gradient_descent(
        self,
        design: np.ndarray,
        targets: np.ndarray,
    ) -> np.ndarray:
        """Iterate w <- w - lr*(2/n)Xᵀ(Xw-y)."""
        weights = np.zeros(design.shape[1], dtype=np.float64)
        self.loss_history_: list[float] = []
        for _ in range(self.n_iters):
            residuals = design @ weights - targets
            self.loss_history_.append(float(np.mean(residuals**2)))
            weights -= self.lr * (2.0 / len(targets)) * (design.T @ residuals)
        return weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Estimate coefficients and return this fitted estimator."""
        features, targets = _validate_xy(X, y)
        design = self._design(features)
        if self.solver == "closed_form":
            weights = self._closed_form(design, targets)
            residuals = design @ weights - targets
            self.loss_history_ = [float(np.mean(residuals**2))]
        else:
            weights = self._gradient_descent(design, targets)
        offset = int(self.fit_intercept)
        self.intercept_ = float(weights[0]) if self.fit_intercept else 0.0
        self.coef_ = weights[offset:].copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return Xw+b for every sample."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.coef_.shape[0]:
            raise ValueError("X has an incompatible shape")
        return features @ self.coef_ + self.intercept_
