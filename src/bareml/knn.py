"""A vectorised Euclidean k-nearest-neighbours classifier."""

from __future__ import annotations

from typing import Self

import numpy as np


class KNNClassifier:
    """Classify from the majority label among stored nearest neighbours."""

    def __init__(self, n_neighbors: int = 5) -> None:
        """Set the positive number of neighbours used for voting."""
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be positive")
        self.n_neighbors = n_neighbors

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Store training rows and integer-encode their sorted class labels."""
        features = np.asarray(X, dtype=np.float64)
        targets = np.asarray(y)
        if features.ndim != 2 or targets.ndim != 1:
            raise ValueError("X must be 2D and y must be 1D")
        if features.shape[0] != targets.shape[0] or features.shape[0] == 0:
            raise ValueError("X and y must have the same non-zero sample count")
        if self.n_neighbors > features.shape[0]:
            raise ValueError("n_neighbors cannot exceed the training sample count")
        self._X = features.copy()
        self.classes_, self._y_encoded = np.unique(targets, return_inverse=True)
        return self

    def _neighbour_codes(self, X: np.ndarray) -> np.ndarray:
        """Use ||a-b||²=||a||²+||b||²-2a·b for all pairwise distances."""
        if not hasattr(self, "_X"):
            raise RuntimeError("fit must be called before prediction")
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self._X.shape[1]:
            raise ValueError("X has an incompatible shape")
        squared = (
            np.sum(features**2, axis=1, keepdims=True)
            + np.sum(self._X**2, axis=1)
            - 2.0 * features @ self._X.T
        )
        nearest = np.argsort(np.maximum(squared, 0.0), axis=1, kind="stable")
        return self._y_encoded[nearest[:, : self.n_neighbors]]

    def _vote_counts(self, X: np.ndarray) -> np.ndarray:
        """Count each row's neighbour labels with one flattened bincount."""
        codes = self._neighbour_codes(X)
        row_offsets = np.arange(codes.shape[0])[:, None] * len(self.classes_)
        flattened = (codes + row_offsets).ravel()
        counts = np.bincount(
            flattened,
            minlength=codes.shape[0] * len(self.classes_),
        )
        return counts.reshape(codes.shape[0], len(self.classes_))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return majority labels, breaking ties towards the lowest label."""
        winners = np.argmax(self._vote_counts(X), axis=1)
        return self.classes_[winners]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class-wise neighbour vote fractions."""
        return self._vote_counts(X) / self.n_neighbors
