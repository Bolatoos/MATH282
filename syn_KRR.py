# Toy dataset: 20 samples, 2 features
from models.KRR import ExactKRR

# Load data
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

# Fit model Training

# Prediction

# Save results