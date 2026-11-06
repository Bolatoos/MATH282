import numpy as np

def rbf_kernel(X1, X2, gamma):
    # Compute the RBF kernel matrix. K_ij = exp(-gamma * ||x_i - x_j||^2)
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)

    x1_sq = np.sum(X1**2, axis=1)[:, None]
    x2_sq = np.sum(X2**2, axis=1)[None, :]

    distances_sq = np.maximum(x1_sq+x2_sq-2*X1@X2.T, 0.0)

    return np.exp(-gamma * distances_sq)


def fit_krr_from_kernel(K_train, y_train, lambda_term):
    # Solve the KRR linear system:(K + lambda_term * I) alpha = y
    n = K_train.shape[0]
    A = K_train.copy()
    A.flat[::n + 1] += lambda_term
    alpha = np.linalg.solve(A, y_train)
    return alpha

class ExactKRR:
    #Exact Kernel Ridge Regression with RBF kernel.
    def __init__(self, gamma=1.0, lambda_term=0.01):
        self.gamma = gamma
        self.lambda_term = lambda_term

    def fit(self, X, y):
        # Fit the KRR model.
        self.X_train_ = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        # Compute training kernel matrix
        K_train = rbf_kernel(
            self.X_train_,
            self.X_train_,
            self.gamma
        )
        # Solve for alpha
        self.alpha_ = fit_krr_from_kernel(
            K_train,
            y,
            self.lambda_term
        )
        return self

    def predict(self, X):
        # Predict target values for new samples.
        X = np.asarray(X, dtype=np.float64)

        # Kernel between test and training samples
        K_test_train = rbf_kernel(
            X,
            self.X_train_,
            self.gamma
        )
        # Prediction
        return K_test_train @ self.alpha_