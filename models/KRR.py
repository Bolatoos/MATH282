import numpy as np

def rbf_kernel(X1, X2, gamma):
    """Compute the RBF kernel matrix between rows of X1 and X2."""
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)

    x1_sq = np.sum(X1**2, axis=1)[:, None]
    x2_sq = np.sum(X2**2, axis=1)[None, :]
    distances_sq = np.maximum(x1_sq + x2_sq - 2 * X1 @ X2.T, 0.0)

    return np.exp(-gamma * distances_sq)


def fit_krr_from_kernel(K_train, y_train, regularization):
    """Solve (K_train + λI) alpha = y_train."""
    n = K_train.shape[0]
    A = K_train.copy()
    A.flat[::n + 1] += regularization
    return np.linalg.solve(A, y_train)


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def cross_validate_krr(X, y, gammas, regularizations, n_folds=5,
                       random_state=42):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X must be 2D and have the same number of rows as y.")

    # One fixed set of folds is used for every parameter combination.
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(y))
    folds = np.array_split(indices, n_folds)

    results = []

    for gamma in gammas:
        # Cache the exact full kernel matrix for this gamma.
        K = rbf_kernel(X, X, gamma)

        for regularization in regularizations:
            fold_rmses = []

            for fold_id in range(n_folds):
                val_idx = folds[fold_id]
                train_idx = np.concatenate(
                    [folds[j] for j in range(n_folds) if j != fold_id]
                )

                K_train = K[np.ix_(train_idx, train_idx)]
                K_val_train = K[np.ix_(val_idx, train_idx)]

                alpha = fit_krr_from_kernel(
                    K_train, y[train_idx], regularization
                )
                predictions = K_val_train @ alpha
                fold_rmses.append(rmse(y[val_idx], predictions))

            result = {
                "gamma": gamma,
                "regularization": regularization,
                "mean_cv_rmse": float(np.mean(fold_rmses)),
                "std_cv_rmse": float(np.std(fold_rmses)),
            }
            results.append(result)

            print(
                f"gamma={gamma:g}, lambda={regularization:g}: "
                f"CV RMSE={result['mean_cv_rmse']:.6f} "
                f"+/- {result['std_cv_rmse']:.6f}"
            )

    best = min(results, key=lambda item: item["mean_cv_rmse"])
    return best, results


class ExactKRR:
    def __init__(self, gamma, regularization):
        self.gamma = gamma
        self.regularization = regularization

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)

        K_train = rbf_kernel(self.X_train_, self.X_train_, self.gamma)
        self.alpha_ = fit_krr_from_kernel(
            K_train, y, self.regularization
        )
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        K_test_train = rbf_kernel(X, self.X_train_, self.gamma)
        return K_test_train @ self.alpha_


# Toy dataset: 20 samples, 2 features
rng = np.random.default_rng(42)
X_train = rng.normal(size=(20, 2))
y_train = np.sin(X_train[:, 0]) + 0.1 * rng.normal(size=20)

best, cv_results = cross_validate_krr(
    X_train,
    y_train,
    gammas=[0.01, 0.1, 1.0],
    regularizations=[1e-4, 1e-2, 1.0],
    n_folds=5,
)

model = ExactKRR(
    gamma=best["gamma"],
    regularization=best["regularization"],
)
model.fit(X_train, y_train)

# Keep the test set out of cross-validation and hyperparameter selection.
# test_predictions = model.predict(X_test)
# print("Test RMSE:", rmse(y_test, test_predictions))