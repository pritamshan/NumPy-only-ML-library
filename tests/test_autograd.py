"""Finite-difference tests for the scalar reverse-mode autograd engine."""

from collections.abc import Callable

import pytest

from bareml.autograd import Value

Expression = Callable[..., Value]


def assert_gradients(
    expression: Expression,
    inputs: tuple[float, ...],
    h: float = 1e-5,
) -> None:
    """Compare reverse-mode gradients with central finite differences."""
    values = tuple(Value(number) for number in inputs)
    expression(*values).backward()

    for index, value in enumerate(values):
        above = list(inputs)
        below = list(inputs)
        above[index] += h
        below[index] -= h
        high = expression(*(Value(number) for number in above)).data
        low = expression(*(Value(number) for number in below)).data
        numerical = (high - low) / (2.0 * h)
        assert value.grad == pytest.approx(numerical, abs=1e-4)


@pytest.mark.parametrize("x", [-2.0, -0.25, 0.0, 1.5, 3.0])
def test_polynomial_gradient(x: float) -> None:
    """Differentiate a cubic polynomial at several points."""

    def polynomial(value: Value) -> Value:
        return 3 * value**3 - 4 * value**2 + 2 * value - 7

    assert_gradients(polynomial, (x,))


@pytest.mark.parametrize("x,y", [(-1.2, 0.7), (0.3, -2.0), (1.1, 1.5)])
def test_chained_nonlinearity_gradient(x: float, y: float) -> None:
    """Differentiate through sigmoid, exponential, logarithm and tanh."""

    def chained(first: Value, second: Value) -> Value:
        return ((first * second).sigmoid() + first.exp().log()).tanh()

    assert_gradients(chained, (x, y))


def test_reused_value_accumulates_gradient() -> None:
    """Accumulate every path when a graph node is reused."""

    def reuse(value: Value) -> Value:
        return value * value + value

    assert_gradients(reuse, (2.5,))


def test_division_and_reverse_subtraction_gradients() -> None:
    """Differentiate division and a scalar-left subtraction."""

    def division(first: Value, second: Value) -> Value:
        return (2 - first) / (second + 1e-8)

    assert_gradients(division, (0.4, 1.7))


@pytest.mark.parametrize("x", [-1.25, 2.5])
def test_relu_gradient_away_from_origin(x: float) -> None:
    """Differentiate ReLU on both smooth branches."""
    assert_gradients(lambda value: value.relu(), (x,))
