"""Learning tests for neural-network modules built on scalar autograd.

The permitted 150-point, 8-unit fallback keeps the scalar test under a minute.
"""

import numpy as np
import pytest

from bareml.autograd import Value
from bareml.nn import MLP, binary_cross_entropy, sgd_step


def make_two_moons(
    n_samples: int = 150,
    noise: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two noisy interleaving half-circles using only NumPy."""
    rng = np.random.default_rng(seed)
    outer_count = n_samples // 2
    inner_count = n_samples - outer_count
    outer_angle = np.linspace(0.0, np.pi, outer_count)
    inner_angle = np.linspace(0.0, np.pi, inner_count)
    outer = np.c_[np.cos(outer_angle), np.sin(outer_angle)]
    inner = np.c_[1.0 - np.cos(inner_angle), 0.5 - np.sin(inner_angle)]
    features = np.vstack([outer, inner])
    features += rng.normal(0.0, noise, size=features.shape)
    targets = np.r_[np.zeros(outer_count), np.ones(inner_count)]
    features = (features - features.mean(axis=0)) / features.std(axis=0)
    return features, targets


def predict_logits(model: MLP, features: np.ndarray) -> list[Value]:
    """Return one scalar logit for each feature row."""
    logits = [model(row.tolist()) for row in features]
    if any(isinstance(logit, list) for logit in logits):
        raise AssertionError("binary MLP must have one output neuron")
    return [logit for logit in logits if isinstance(logit, Value)]


def accuracy(model: MLP, features: np.ndarray, targets: np.ndarray) -> float:
    """Return binary accuracy obtained by thresholding logits at zero."""
    predictions = [int(logit.data >= 0.0) for logit in predict_logits(model, features)]
    return float(np.mean(np.asarray(predictions) == targets))


def train_mlp(
    model: MLP,
    features: np.ndarray,
    targets: np.ndarray,
) -> tuple[list[float], int]:
    """Train with full-batch SGD, clearing accumulated gradients each epoch."""
    losses: list[float] = []
    epochs_used = 300
    target_list = targets.tolist()
    for epoch in range(300):
        logits = predict_logits(model, features)
        loss = binary_cross_entropy(logits, target_list)
        losses.append(loss.data)
        model.zero_grad()
        loss.backward()
        sgd_step(model.parameters(), lr=0.5)
        if (
            epoch >= 50
            and epoch % 10 == 0
            and accuracy(model, features, targets) >= 0.95
        ):
            epochs_used = epoch + 1
            break
    return losses, epochs_used


@pytest.mark.slow
def test_mlp_learns_two_moons() -> None:
    """Fit a two-hidden-layer MLP to at least 95% training accuracy."""
    features, targets = make_two_moons()
    model = MLP(2, [8, 8, 1], activation="tanh", seed=0)
    losses, epochs_used = train_mlp(model, features, targets)
    final_accuracy = accuracy(model, features, targets)
    print(f"epochs used: {epochs_used}; final accuracy: {final_accuracy:.3f}")
    assert losses[50] < losses[0]
    assert final_accuracy >= 0.95
