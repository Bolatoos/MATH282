import numpy as np


def rbf_kernel(X1, X2, gamma):
    """Compute exp(-gamma * squared distance) for every pair of rows."""
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    x1_sq = np.sum(X1**2, axis=1)[:, None]
    x2_sq = np.sum(X2**2, axis=1)[None, :]

    distances_sq = X1 @ X2.T
    distances_sq *= -2.0
    distances_sq += x1_sq
    distances_sq += x2_sq
    np.maximum(distances_sq, 0.0, out=distances_sq)
    distances_sq *= -gamma
    return np.exp(distances_sq, out=distances_sq)


class NystromKRR:
    """Approximate RBF kernel ridge regression with sampled landmarks."""

    def __init__(
        self, gamma=1.0, lambda_term=0.01, n_components=500,
        random_state=42, batch_size=4096,
    ):
        self.gamma = gamma
        self.lambda_term = lambda_term
        self.n_components = n_components
        self.random_state = random_state
        self.batch_size = batch_size

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.size:
            raise ValueError("X must be nonempty and have one row per target value.")
        if not np.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("gamma must be positive and finite.")
        if not np.isfinite(self.lambda_term) or self.lambda_term <= 0:
            raise ValueError("lambda_term must be positive and finite.")
        if not isinstance(self.n_components, (int, np.integer)) or self.n_components < 1:
            raise ValueError("n_components must be a positive integer.")
        if not isinstance(self.batch_size, (int, np.integer)) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")

        n_samples = X.shape[0]
        m = min(self.n_components, n_samples)
        rng = np.random.default_rng(self.random_state)
        # A fixed seed gives nested landmark sets when only m changes.
        indices = rng.permutation(n_samples)[:m]
        landmarks = X[indices]

        W = rbf_kernel(landmarks, landmarks, self.gamma)
        eigenvalues, eigenvectors = np.linalg.eigh(W)
        # Remove numerical null directions, e.g. from duplicate landmarks.
        tolerance = np.finfo(W.dtype).eps * m * eigenvalues[-1]
        keep = eigenvalues > tolerance
        basis = eigenvectors[:, keep] / np.sqrt(eigenvalues[keep])

        # Accumulate the ridge system without storing the full feature matrix.
        rank = basis.shape[1]
        gram = self.lambda_term * np.eye(rank)
        rhs = np.zeros(rank)
        for start in range(0, n_samples, self.batch_size):
            stop = min(start + self.batch_size, n_samples)
            C_batch = rbf_kernel(X[start:stop], landmarks, self.gamma)
            Z_batch = C_batch @ basis
            gram += Z_batch.T @ Z_batch
            rhs += Z_batch.T @ y[start:stop]

        weights = np.linalg.solve(gram, rhs)
        self.landmark_coef_ = basis @ weights
        self.landmarks_ = landmarks
        self.gamma_ = self.gamma
        self.n_components_ = m
        return self

    def predict(self, X):
        if not hasattr(self, "landmarks_"):
            raise ValueError("Call fit before predict.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.landmarks_.shape[1]:
            raise ValueError("X must be 2D and match the training feature count.")

        predictions = np.empty(X.shape[0], dtype=np.float64)
        for start in range(0, X.shape[0], self.batch_size):
            stop = min(start + self.batch_size, X.shape[0])
            C_batch = rbf_kernel(X[start:stop], self.landmarks_, self.gamma_)
            predictions[start:stop] = C_batch @ self.landmark_coef_
        return predictions
