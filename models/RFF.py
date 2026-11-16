import numpy as np


def rff_features(X, W, b):
    """
    Map X to random Fourier features for an RBF kernel.

    For k(x, x') = exp(-gamma * ||x - x'||^2):
        W ~ N(0, 2 * gamma * I)
        b ~ Uniform(0, 2*pi)
    """
    X = np.asarray(X, dtype=np.float64)
    Z = np.sqrt(2.0 / W.shape[1]) * np.cos(X @ W + b)
    return Z


class RFF:
    """Kernel Ridge Regression using Random Fourier Features."""

    def __init__(self, gamma=1.0, lambda_term=0.01,
                 n_components=1000, random_state=42):
        self.gamma = gamma
        self.lambda_term = lambda_term
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y):
        """Fit RFF features, then solve the ridge regression system."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if self.gamma <= 0:
            raise ValueError("gamma must be positive.")
        if self.n_components <= 0:
            raise ValueError("n_components must be positive.")

        rng = np.random.default_rng(self.random_state)

        # Frequencies for the RBF kernel
        self.W_ = rng.normal(
            loc=0.0,
            scale=np.sqrt(2.0 * self.gamma),
            size=(X.shape[1], self.n_components),
        )

        # Random phase shifts
        self.b_ = rng.uniform(
            low=0.0,
            high=2.0 * np.pi,
            size=self.n_components,
        )

        # Transform training inputs into RFF features
        Z = rff_features(X, self.W_, self.b_)

        # Solve: (Z.T @ Z + lambda * I) @ weights = Z.T @ y
        A = Z.T @ Z
        A.flat[::self.n_components + 1] += self.lambda_term
        rhs = Z.T @ y

        self.weights_ = np.linalg.solve(A, rhs)
        return self

    def predict(self, X):
        """Predict using the learned RFF feature weights."""
        X = np.asarray(X, dtype=np.float64)
        Z = rff_features(X, self.W_, self.b_)
        return Z @ self.weights_