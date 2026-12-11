"""
linear_regression.py

Session 5 - Practice 2: Linear regression from scratch (TDD + PyTest).

The model is trained with plain batch gradient descent on the mean squared
error. No scikit-learn, no autograd - the gradients are derived by hand.

Model
-----
    y_hat = X @ w + b

Loss (MSE, with the 1/n averaging convention)
---------------------------------------------
    L = (1/n) * sum_i (y_hat_i - y_i)^2

Gradients
---------
    dL/dw = (2/n) * X^T @ (y_hat - y)
    dL/db = (2/n) * sum_i (y_hat_i - y_i)

Update rule
-----------
    w <- w - lr * dL/dw
    b <- b - lr * dL/db
"""

import numpy as np


class MyOwnLinearRegression:
    """Ordinary least squares fitted by gradient descent."""

    def __init__(self, learning_rate=0.001, n_iters=10000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []          # MSE recorded once per iteration

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape

        # Initialize parameters at zero: a standard, symmetric starting point.
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            # 1. Forward pass
            y_predicted = np.dot(X, self.weights) + self.bias

            # 2. Gradients of the MSE
            error = y_predicted - y
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # 3. Gradient descent step
            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db

            self.loss_history.append(float(np.mean(error ** 2)))

        return self

    # -------------------------------------------------------------- predict
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.dot(X, self.weights) + self.bias

    # ------------------------------------------------------------ utilities
    def score(self, X, y):
        """Coefficient of determination R^2 (1.0 = perfect fit)."""
        y = np.asarray(y, dtype=float).ravel()
        y_hat = self.predict(X)
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    def mse(self, X, y):
        """Mean squared error on the given data."""
        y = np.asarray(y, dtype=float).ravel()
        return float(np.mean((self.predict(X) - y) ** 2))
