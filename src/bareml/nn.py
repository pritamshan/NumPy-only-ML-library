"""Small neural-network building blocks backed by scalar autograd."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Literal, TypeAlias

from bareml.autograd import Value

Activation: TypeAlias = Literal["tanh", "relu", "linear"]
ScalarInput: TypeAlias = Value | float


class Module:
    """Base class for objects containing trainable scalar parameters."""

    def parameters(self) -> list[Value]:
        """Return this module's trainable scalar parameters."""
        return []

    def zero_grad(self) -> None:
        """Set parameter gradients to zero before reverse-mode accumulation."""
        for parameter in self.parameters():
            parameter.grad = 0.0


class Neuron(Module):
    """Compute an activated affine map of scalar inputs."""

    def __init__(
        self,
        n_inputs: int,
        activation: Activation = "tanh",
        rng: random.Random | None = None,
    ) -> None:
        """Initialise weights uniformly in ±1/sqrt(n_inputs)."""
        if n_inputs < 1:
            raise ValueError("n_inputs must be positive")
        if activation not in {"tanh", "relu", "linear"}:
            raise ValueError(f"unsupported activation: {activation}")
        generator = rng if rng is not None else random.Random()
        scale = 1.0 / math.sqrt(n_inputs)
        self.weights = [
            Value(generator.uniform(-scale, scale)) for _ in range(n_inputs)
        ]
        self.bias = Value(0.0)
        self.activation = activation

    def __call__(self, inputs: Sequence[ScalarInput]) -> Value:
        """Return activation(sum(w_i*x_i) + b)."""
        if len(inputs) != len(self.weights):
            raise ValueError(f"expected {len(self.weights)} inputs, got {len(inputs)}")
        output = self.bias + sum(
            (weight * value for weight, value in zip(self.weights, inputs)),
            start=Value(0.0),
        )
        if self.activation == "tanh":
            return output.tanh()
        if self.activation == "relu":
            return output.relu()
        return output

    def parameters(self) -> list[Value]:
        """Return the neuron's weights followed by its bias."""
        return [*self.weights, self.bias]


class Layer(Module):
    """Apply several neurons to the same input vector."""

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        activation: Activation,
        rng: random.Random,
    ) -> None:
        """Create n_outputs neurons sharing one random-number stream."""
        if n_outputs < 1:
            raise ValueError("n_outputs must be positive")
        self.neurons = [
            Neuron(n_inputs, activation, rng) for _ in range(n_outputs)
        ]

    def __call__(self, inputs: Sequence[ScalarInput]) -> list[Value] | Value:
        """Return all neuron outputs, unwrapping a single-neuron layer."""
        outputs = [neuron(inputs) for neuron in self.neurons]
        return outputs[0] if len(outputs) == 1 else outputs

    def parameters(self) -> list[Value]:
        """Return every neuron parameter in layer order."""
        return [
            parameter
            for neuron in self.neurons
            for parameter in neuron.parameters()
        ]


class MLP(Module):
    """Compose fully connected layers into a multilayer perceptron."""

    def __init__(
        self,
        n_inputs: int,
        layer_sizes: Sequence[int],
        activation: Activation = "tanh",
        seed: int = 0,
    ) -> None:
        """Build hidden layers with activation and a linear output layer."""
        if not layer_sizes:
            raise ValueError("layer_sizes must contain at least one layer")
        rng = random.Random(seed)
        widths = [n_inputs, *layer_sizes]
        self.layers = [
            Layer(
                widths[index],
                widths[index + 1],
                "linear" if index == len(layer_sizes) - 1 else activation,
                rng,
            )
            for index in range(len(layer_sizes))
        ]

    def __call__(self, inputs: Sequence[ScalarInput]) -> list[Value] | Value:
        """Pass inputs through each layer and return raw final logits."""
        outputs: Sequence[ScalarInput] | Value = inputs
        for layer in self.layers:
            layer_inputs = [outputs] if isinstance(outputs, Value) else outputs
            outputs = layer(layer_inputs)
        return outputs

    def parameters(self) -> list[Value]:
        """Return every trainable parameter in network order."""
        return [
            parameter
            for layer in self.layers
            for parameter in layer.parameters()
        ]


def binary_cross_entropy(logits: list[Value], targets: list[float]) -> Value:
    """Return mean BCE, adding 1e-12 inside sigmoid-probability logarithms."""
    if not logits or len(logits) != len(targets):
        raise ValueError("logits and targets must be non-empty and equally sized")
    losses = []
    for logit, target in zip(logits, targets):
        probability = logit.sigmoid()
        losses.append(
            -(target * (probability + 1e-12).log())
            - (1.0 - target) * (1.0 - probability + 1e-12).log()
        )
    return sum(losses, start=Value(0.0)) / len(losses)


def sgd_step(params: list[Value], lr: float) -> None:
    """Apply theta <- theta - learning_rate * d(loss)/d(theta)."""
    if lr <= 0.0:
        raise ValueError("lr must be positive")
    for parameter in params:
        parameter.data -= lr * parameter.grad
