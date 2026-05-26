"""Self-contained smoke tests for the classical NumPy estimators."""

import numpy as np
import pytest

from bareml.kmeans import KMeans
from bareml.knn import KNNClassifier
from bareml.linear import LinearRegression
from bareml.logistic import LogisticRegression
from bareml.metrics import accuracy, log_loss, mse, roc_auc


def test_linear_solvers_agree() -> None:
    """Check analytical and iterative ordinary least squares agree."""
    rng = np.random.default_rng(4)
    features = rng.normal(size=(120, 4))
    targets = features @ np.array([1.5, -2.0, 0.25, 3.0]) + 0.7
    closed = LinearRegression(solver="closed_form").fit(features, targets)
    gd = LinearRegression(solver="gd", lr=0.05, n_iters=2_000).fit(
        features,
        targets,
    )
    assert np.allclose(closed.coef_, gd.coef_, atol=1e-3)
    assert closed.intercept_ == pytest.approx(gd.intercept_, abs=1e-3)


def test_logistic_regression_separates_blobs() -> None:
    """Fit two clearly separated Gaussian blobs."""
    rng = np.random.default_rng(8)
    negative = rng.normal(loc=-2.0, scale=0.5, size=(60, 2))
    positive = rng.normal(loc=2.0, scale=0.5, size=(60, 2))
    features = np.vstack((negative, positive))
    targets = np.r_[np.zeros(60), np.ones(60)]
    model = LogisticRegression(lr=0.1, n_iters=1_000).fit(features, targets)
    assert accuracy(targets, model.predict(features)) >= 0.9
    assert model.predict_proba(features).shape == (120, 2)


def test_one_neighbour_memorises_training_data() -> None:
    """Ensure k=1 assigns every distinct training point its own label."""
    features = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
    targets = np.array([2, 1, 2, 3])
    model = KNNClassifier(n_neighbors=1).fit(features, targets)
    assert np.array_equal(model.predict(features), targets)


def test_kmeans_reduces_inertia_and_finds_each_cluster() -> None:
    """Check Lloyd updates monotonically reduce the assignment objective."""
    rng = np.random.default_rng(12)
    centres = np.array([[-4.0, -4.0], [0.0, 4.0], [4.0, -3.0]])
    clouds = [rng.normal(centre, 0.35, size=(30, 2)) for centre in centres]
    model = KMeans(n_clusters=3, seed=2, n_init=3).fit(np.vstack(clouds))
    assert np.all(np.diff(model.inertia_history_) <= 1e-12)
    assert len(model.inertia_history_) == model.n_iter_
    assert np.unique(model.labels_).size == 3


def test_metrics_match_hand_computed_examples() -> None:
    """Verify each metric on small values with transparent arithmetic."""
    assert accuracy(np.array([0, 1, 1]), np.array([0, 0, 1])) == pytest.approx(2 / 3)
    assert mse(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(2.0)
    assert log_loss(np.array([0, 1]), np.array([0.25, 0.75])) == pytest.approx(
        -np.log(0.75)
    )
    # Positives beat three of four negative-positive pairs, so AUC = 3/4.
    assert roc_auc(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.4, 0.35, 0.8]),
    ) == pytest.approx(0.75)
    # One tied pair contributes half: (1.5 + 2) / 4 = 0.875.
    assert roc_auc(
        np.array([0, 1, 0, 1]),
        np.array([0.5, 0.5, 0.2, 0.8]),
    ) == pytest.approx(0.875)
