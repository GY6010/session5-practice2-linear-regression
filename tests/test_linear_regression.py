"""
tests/test_linear_regression.py

TDD suite for MyOwnLinearRegression.

Step 2 of the practice wrote the first test *before* the class existed, so it
failed with ModuleNotFoundError - that is the **Red** step. The class was then
implemented to make it pass (**Green**).
"""

import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from linear_regression import MyOwnLinearRegression


def test_linear_regression_on_random_data():
    """Recover the true coefficients of y = 3x + 2 + noise."""
    # Generate synthetic data: y = 3*x + 2 + noise
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    true_weight = 3.0
    true_bias = 2.0
    y = true_weight * X.flatten() + true_bias + np.random.randn(100) * 0.5

    model = MyOwnLinearRegression(learning_rate=0.01, n_iters=2000)
    model.fit(X, y)

    # After training, weight should be close to 3, bias close to 2
    assert abs(model.weights[0] - 3.0) < 0.3
    assert abs(model.bias - 2.0) < 0.3


def test_predict_returns_correct_shape():
    """predict() must return one value per input row."""
    model = MyOwnLinearRegression()
    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape


# ------------------------------------------------------- extra safety checks
def test_loss_decreases_monotonically_on_clean_data():
    """Gradient descent with a sane learning rate must not increase the loss."""
    np.random.seed(0)
    X = np.random.rand(80, 1) * 10
    y = 4.0 * X.flatten() + 1.0

    model = MyOwnLinearRegression(learning_rate=0.01, n_iters=300)
    model.fit(X, y)

    assert model.loss_history[-1] < model.loss_history[0]
    # A few tiny numerical bumps are acceptable; a runaway is not.
    assert model.loss_history[-1] < 1e-2


def test_fit_handles_multiple_features():
    """The same code path must work for more than one feature."""
    np.random.seed(1)
    X = np.random.rand(200, 3)
    true_w = np.array([2.0, -1.5, 0.5])
    y = X @ true_w + 0.7

    model = MyOwnLinearRegression(learning_rate=0.5, n_iters=3000)
    model.fit(X, y)

    assert np.allclose(model.weights, true_w, atol=0.1)
    assert abs(model.bias - 0.7) < 0.1


def test_fit_does_not_mutate_inputs():
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 6.0])
    X_copy, y_copy = X.copy(), y.copy()

    MyOwnLinearRegression(learning_rate=0.01, n_iters=50).fit(X, y)

    assert np.array_equal(X, X_copy) and np.array_equal(y, y_copy)
