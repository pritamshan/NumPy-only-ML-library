"""A readable scalar reverse-mode automatic differentiation engine."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeAlias

Scalar: TypeAlias = int | float


class Value:
    """Store a scalar and its gradient in a reverse-mode computation graph."""

    def __init__(
        self,
        data: Scalar,
        _children: tuple[Value, ...] = (),
        _op: str = "",
    ) -> None:
        """Create a scalar graph node with an initially zero derivative."""
        self.data: float = float(data)
        self.grad: float = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Value] = set(_children)
        self._op: str = _op

    @staticmethod
    def _coerce(other: Value | Scalar) -> Value:
        """Convert a Python scalar to a constant graph node."""
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other: Value | Scalar) -> Value:
        """Add values; d(a + b)/da = d(a + b)/db = 1."""
        other = self._coerce(other)
        result = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += result.grad
            other.grad += result.grad

        result._backward = _backward
        return result

    def __radd__(self, other: Scalar) -> Value:
        """Add in reverse order; d(a + b)/da = d(a + b)/db = 1."""
        return self + other

    def __mul__(self, other: Value | Scalar) -> Value:
        """Multiply values; d(ab)/da = b and d(ab)/db = a."""
        other = self._coerce(other)
        result = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * result.grad
            other.grad += self.data * result.grad

        result._backward = _backward
        return result

    def __rmul__(self, other: Scalar) -> Value:
        """Multiply in reverse order; d(ab)/da = b and d(ab)/db = a."""
        return self * other

    def __neg__(self) -> Value:
        """Negate a value; d(-a)/da = -1."""
        return self * -1.0

    def __sub__(self, other: Value | Scalar) -> Value:
        """Subtract values; d(a - b)/da = 1 and d(a - b)/db = -1."""
        return self + -self._coerce(other)

    def __rsub__(self, other: Scalar) -> Value:
        """Subtract from a scalar; d(a - b)/db = -1."""
        return self._coerce(other) - self

    def __truediv__(self, other: Value | Scalar) -> Value:
        """Divide; d(a/b)/da = 1/b and d(a/b)/db = -a/b**2."""
        return self * self._coerce(other) ** -1

    def __rtruediv__(self, other: Scalar) -> Value:
        """Divide a scalar by this value; d(a/b)/db = -a/b**2."""
        return self._coerce(other) / self

    def __pow__(self, exponent: Scalar) -> Value:
        """Raise to a constant power; d(a**p)/da = p*a**(p-1)."""
        if not isinstance(exponent, (int, float)):
            raise TypeError("Value exponents must be int or float constants")
        result = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            local = 0.0 if exponent == 0 else exponent * self.data ** (exponent - 1)
            self.grad += local * result.grad

        result._backward = _backward
        return result

    def exp(self) -> Value:
        """Apply the exponential; d(exp(a))/da = exp(a)."""
        result = Value(math.exp(self.data), (self,), "exp")

        def _backward() -> None:
            self.grad += result.data * result.grad

        result._backward = _backward
        return result

    def log(self) -> Value:
        """Apply the natural logarithm; d(log(a))/da = 1/a."""
        result = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += result.grad / self.data

        result._backward = _backward
        return result

    def tanh(self) -> Value:
        """Apply hyperbolic tangent; d(tanh(a))/da = 1 - tanh(a)**2."""
        result = Value(math.tanh(self.data), (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - result.data**2) * result.grad

        result._backward = _backward
        return result

    def relu(self) -> Value:
        """Apply ReLU; its derivative is 1 for a > 0 and 0 otherwise."""
        result = Value(max(0.0, self.data), (self,), "relu")

        def _backward() -> None:
            self.grad += float(self.data > 0.0) * result.grad

        result._backward = _backward
        return result

    def sigmoid(self) -> Value:
        """Apply sigmoid; d(sigmoid(a))/da = sigmoid(a)*(1-sigmoid(a))."""
        if self.data >= 0.0:
            inverse = math.exp(-self.data)
            value = 1.0 / (1.0 + inverse)
        else:
            exponent = math.exp(self.data)
            value = exponent / (1.0 + exponent)
        result = Value(value, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += result.data * (1.0 - result.data) * result.grad

        result._backward = _backward
        return result

    def backward(self) -> None:
        """Apply the chain rule in reverse topological order from this node."""
        ordered: list[Value] = []
        visited: set[Value] = set()

        def build(node: Value) -> None:
            if node in visited:
                return
            visited.add(node)
            for parent in node._prev:
                build(parent)
            ordered.append(node)

        build(self)
        self.grad = 1.0
        for node in reversed(ordered):
            node._backward()

    def __repr__(self) -> str:
        """Return the scalar data and current gradient for debugging."""
        return f"Value(data={self.data}, grad={self.grad})"
